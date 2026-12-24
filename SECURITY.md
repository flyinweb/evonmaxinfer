# Security Policy

## Supported Versions

| Version | Supported |
| :--- | :--- |
| `0.1.x` (`main`) | Yes |

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on `flyinweb/evonmaxinfer` rather than opening a public issue. Include:
- Affected crate/module and version/commit SHA.
- Minimal reproduction steps (avoiding private weights or secrets).
- Impact assessment (e.g., arbitrary file read via snapshot path, OOM/DoS bypass of 12 GiB guard, malformed GGUF parser crash).

## Hardening Principles

- `evonmaxinfer-server` binds to `127.0.0.1` by default.
- GGUF parsing validates header magic, version, tensor bounds, and overflow before indexing.
- NVMe prefix snapshots verify magic bytes, version, and CRC32 checksum before loading.
- `unsafe_op_in_unsafe_fn = "deny"` is enforced across the entire workspace.
