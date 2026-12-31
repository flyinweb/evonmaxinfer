# CLAUDE.md

See [AGENTS.md](./AGENTS.md) for the canonical coding-agent playbook, crate boundaries, hard invariants, and PR checklist.

## Quick Commands

```sh
make ci            # fmt + clippy -D warnings + tests + rustdoc + metal-check (-Werror)
make test          # Run workspace tests (includes live Metal GPU parity & lts_evonwork_contract)
make test-gguf-real # Set EVON_MODEL_DIR=/path/to/iq1-research-v1 to verify real 35B GGUF loading
make metal-check   # Validate all 8 .metal shaders via xcrun (-std=metal3.2 -Wall -Wextra -Werror)
cargo test -p evon-server --test lts_evonwork_contract --locked
```

## Key Context Pointers

- Repository index for LLMs: [`llms.txt`](./llms.txt)
- System design & ADRs: [`ARCHITECTURE.md`](./ARCHITECTURE.md)
- Open `< 2 s` TTFT framework & client integration guide: [`docs/TTFT_INTEGRATION_GUIDE.md`](./docs/TTFT_INTEGRATION_GUIDE.md) · [`docs/TTFT_FRAMEWORK.md`](./docs/TTFT_FRAMEWORK.md)
- Self-hosted CI/CD runners & security: [`docs/CICD_MIGRATION.md`](./docs/CICD_MIGRATION.md)
- Release changelog: [`CHANGELOG.md`](./CHANGELOG.md)
- Machine-readable experiment index: [`experiments/manifest.json`](./experiments/manifest.json)
- Dual-host performance report & historical archive: [`experiments/REPORT.md`](./experiments/REPORT.md)
