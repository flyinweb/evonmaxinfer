# Security Policy

## Supported Versions

| Version | Supported | Notes |
| :--- | :--- | :--- |
| `0.1.40-lts` (`lts/v0.1.40` & `main`) | Yes | Current LTS branch & release (`evonwork-v1`, Issues `#30..#34`, `#37..#39`, `#41..#45` resolved; live `/nano/diagnostics` `<= 1.0%` overhead, multi-slot warmup + scoped tenant isolation, `evonwork-policy-v1`, `evonwork-plans-v1`, distinct per-completion tool call IDs, `188/200` BFCL V4 multiple + `30/30` irrelevance + `5/5` parity on both Macs) |
| `0.1.37-lts` (`lts/v0.1.37`) | Yes | Previous immutable LTS tag & branch (frozen `evonwork-v1` contract) |
| `0.1.25-lts` (`lts/v0.1.25`) | Yes | Previous immutable LTS tag & branch (frozen `evonwork-v1` contract) |
| `0.1.24-lts` (`lts/v0.1.24`) | Yes | Previous immutable LTS tag & branch (frozen `evonwork-v1` contract) |
| `0.1.23-lts` | Yes | First immutable LTS tag (frozen `evonwork-v1` contract) |

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on `flyinweb/evonmaxinfer` rather than opening a public issue. Include:
- Affected crate/module and version/commit SHA.
- Minimal reproduction steps (avoiding private weights or secrets).
- Impact assessment (e.g., arbitrary file read via snapshot path, OOM/DoS bypass of 12 GiB guard, malformed GGUF parser crash).

## Hardening Principles

- `evonmaxinfer-server` binds to `127.0.0.1` by default and proxies zero external traffic in native `--model-dir` mode.
- GGUF parsing validates header magic, version, tensor bounds, and overflow before indexing.
- `EVONSNAP` v2 NVMe checkpoints enforce `0o700` directory / `0o600` temp file creation, symlink rejection, pre-allocation size validation, `32 B` model/tokenizer/quant/kv_mode fingerprint verification, `CRC32` integrity checks, and atomic rename with macOS `fcntl(F_NOCACHE, 1)` streaming.
- API authentication stores pure-Rust SHA-256 digests of `evk_` 256-bit CSPRNG tokens only (`0o600` atomic rename), compares digests in constant time (`subtle`), fails closed on `/admin/*`, and isolates `prompt_cache_key` per tenant.
- Self-hosted GitHub Actions enforce `environment: owner-main / owner-approval` deployment-review gates, SHA-pinned third-party actions, and least-privilege `permissions:`.
- `unsafe_op_in_unsafe_fn = "deny"` is enforced across the entire workspace.
