# CLAUDE.md

See [AGENTS.md](./AGENTS.md) for the canonical coding-agent playbook, crate boundaries, hard invariants, and PR checklist.

## Quick Commands

```sh
make ci            # fmt + clippy -D warnings + tests + rustdoc + metal-check
make test          # Run workspace tests (includes live Metal GPU parity tests on Apple Silicon)
make test-gguf-real # Set EVON_MODEL_DIR=/path/to/iq1-research-v1 to verify real 35B GGUF loading
make metal-check   # Validate all .metal shaders via xcrun
```

## Key Context Pointers

- Repository index for LLMs: [`llms.txt`](./llms.txt)
- System design & ADRs: [`ARCHITECTURE.md`](./ARCHITECTURE.md)
- Machine-readable experiment index: [`experiments/manifest.json`](./experiments/manifest.json)
- Full Waves 0–9 experiment report: [`experiments/REPORT.md`](./experiments/REPORT.md)
