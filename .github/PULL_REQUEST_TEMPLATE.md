## Summary
<!-- Concise summary of changes and motivation. Link issue with Closes #N or Refs #N. -->

## Type of Change
- [ ] `feat` (new capability / kernel / endpoint)
- [ ] `perf` (verified optimization with A/B benchmark)
- [ ] `fix` (bug / correctness / safety fix)
- [ ] `docs` / `chore` / `test`

## Hard Invariant Gate (Required)
- [ ] `make fmt` passed
- [ ] `make clippy` (`-D warnings`) passed
- [ ] `make test` passed (including Metal GPU parity tests on Apple Silicon if applicable)
- [ ] `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps` passed
- [ ] No personal absolute paths, tokens, or model weights committed
- [ ] Every `unsafe` block includes a `// SAFETY:` comment

## Performance / Accuracy Evidence (if touching kernels, KV, MTP, or sampling)
- Active Core: `_____ GiB` (cap: `<= 12.0 GiB`)
- Peak RSS: `_____ GiB` (cap: `<= 11.5 GiB`)
- Swap Delta: `_____ MB` (cap: `0.0 MB`)
- Parity / 64K KLD: `_____` (cap: `100%` greedy parity, `KLD <= 0.04`)
- `presence_penalty`: `0.0` for coding-agent presets
