# Security Policy

## Supported Versions

| Version | Supported | Notes |
| :--- | :--- | :--- |
| `0.1.41-lts` (`lts/v0.1.41` & `main`) | Yes | Current LTS branch & release (`evonwork-v1` + `evonwork-ttft-packs-v1`, resolves `#46` 40-tool Standard cartridge + HiRadix/Oracle 4-zone `SGA/PGA` + restart-persistent manifest + `allowed_tools` + `cache_control` + sandboxed `.rhai` normalizer; prior `#30..#34, #37..#39, #41..#45` preserved) |
| `0.1.40-lts` (`lts/v0.1.40`) | Yes | Previous immutable LTS tag & branch (`evonwork-v1`, Issues `#30..#34`, `#37..#39`, `#41..#45` resolved) |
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
- `EVONSNAP` v2 NVMe checkpoints and `sga_radix_manifest.json` enforce `0o700` directory / `0o600` temp file creation, symlink rejection, pre-allocation size validation, `32 B` model/tokenizer/quant/kv_mode fingerprint verification, `CRC32` integrity checks, and atomic rename with macOS `fcntl(F_NOCACHE, 1)` streaming.
- Pluggable TTFT pack security (`evonwork-ttft-packs-v1`):
  - The pure-Rust `.rhai`-subset normalizer (`crates/evon-server/src/ttft_script.rs`) is strictly zero-I/O (no filesystem, network, env, process, FFI, or `unsafe` access), capped at `50,000` operations, `1 MiB` strings, and `64 KiB` source bytes.
  - Registering or replacing `normalizer_rhai` over HTTP (`PUT /v1/ttft/packs/{id}`) requires **`--admin-key`** authorization.
  - Packs marked `scope = "public"` reject host home-directory paths (`/Users/`, `/home/`, `C:\Users\`) to prevent cross-tenant or accidental path leakage.
  - Authenticated `KeyRole::User` callers on `/v1/ttft/packs` are strictly forced into their own tenant scope and cannot read, overwrite, or delete `public` or other tenants' packs.
- API authentication stores pure-Rust SHA-256 digests of `evk_` 256-bit CSPRNG tokens only (`0o600` atomic rename), compares digests in constant time (`subtle`), fails closed on `/admin/*`, and isolates `prompt_cache_key` per tenant.
- Self-hosted GitHub Actions enforce `environment: owner-main / owner-approval` deployment-review gates, SHA-pinned third-party actions, and least-privilege `permissions:`.
- `unsafe_op_in_unsafe_fn = "deny"` is enforced across the entire workspace.
