# GitHub Actions CI/CD Setup (All-Local Apple M2 Max)

All repository CI/CD workflows for `flyinweb/evonmaxinfer` run on self-hosted runners hosted on the local Apple M2 Max workstation and triggered by GitHub Actions. The only intentional exception is `check-linux-fork-pr` in `.github/workflows/ci.yml`, which stays on `ubuntu-latest` so untrusted external fork pull requests never execute on the local machine.

> **Important**: Never commit runner registration tokens, personal paths, or secrets into the repository.

## Security Hardening
- **Fork PR approval policy**: Enforced as `all_external_contributors` on GitHub (`repos/flyinweb/evonmaxinfer/actions/permissions/fork-pr-contributor-approval`), so every external contributor PR requires explicit maintainer approval before any workflow can run.
- **Deployment-review environment gates**: All 5 self-hosted jobs require GitHub `environment:` protection (`owner-approval` on `bench-gate.yml` and `release.yml`; `owner-main` for non-forced pushes to `main` by the repository owner and `owner-approval` otherwise on all 3 `ci.yml` jobs).
- **SHA-pinned third-party Actions**: All workflow `uses:` references are pinned to immutable 40-character commit SHAs (`actions/checkout`, `dtolnay/rust-toolchain`, `Swatinem/rust-cache`, `softprops/action-gh-release`).
- **Least-privilege permissions**: `.github/workflows/ci.yml` and `.github/workflows/bench-gate.yml` declare `permissions: { contents: read }`; only `.github/workflows/release.yml` declares `contents: write`.
- **Untrusted fork isolation**: `check-linux-fork-pr` runs on GitHub-hosted `ubuntu-latest` rather than self-hosted local runners.

## 1. Active Runner Inventory

| ID | Runner Name | Host Runtime | OS / Arch | Labels | Service / Lifecycle |
| :---: | :--- | :--- | :--- | :--- | :--- |
| `23` | `evon-m2max-macos` | Native host (`$HOME/work/evonmaxinfer/runners/macos`) | macOS ARM64 | `self-hosted`, `macOS`, `ARM64`, `evon-local`, `metal` | LaunchAgent `actions.runner.flyinweb-evonmaxinfer.evon-m2max-macos` |
| `24` | `evon-m2max-linux` | Dedicated Tart VM (`evonmaxinfer-linux-vm`, 4 vCPU / 8 GiB RAM, Ubuntu 24.04.5 LTS) | Linux ARM64 | `self-hosted`, `Linux`, `ARM64`, `evon-local`, `vm` | Host LaunchAgent `org.evonmaxinfer.ci-linux-vm` + guest systemd `actions.runner.flyinweb-evonmaxinfer.evon-m2max-linux.service` |

### Retired Runners
- `id: 2` (`evon-linux-vm`) — removed after `evon-m2max-linux` (`id: 24`) came online.
- `id: 3` (`evon-m1max-macos`) — removed after `evon-m2max-macos` (`id: 23`) came online.

## 2. Workflow Routing Table

| Workflow File | Job | `runs-on` | Purpose |
| :--- | :--- | :--- | :--- |
| `.github/workflows/ci.yml` | `check-linux` | `[self-hosted, Linux, ARM64, evon-local]` | `fmt`, `clippy -D warnings`, `cargo test --workspace`, `cargo doc -D warnings` |
| `.github/workflows/ci.yml` | `check-macos-arm64` | `[self-hosted, macOS, ARM64, evon-local]` | Offline Metal 3.2 shader compile, `fmt`, `clippy -D warnings`, GPU tests, release build |
| `.github/workflows/ci.yml` | `check-linux-fork-pr` | `ubuntu-latest` | Security-isolated check for untrusted external fork PRs |
| `.github/workflows/bench-gate.yml` | `verify-manifest` | `[self-hosted, macOS, ARM64, evon-local]` | `experiments/manifest.json` gate verification & `python3 -m py_compile` |
| `.github/workflows/release.yml` | `build-macos-arm64` | `[self-hosted, macOS, ARM64, evon-local]` | Test, `--locked` release build, clean `dist/` packaging, SHA256, GitHub Release publish |

## 3. Operations & Diagnostics

Check live GitHub runner status:
```bash
gh api repos/flyinweb/evonmaxinfer/actions/runners \
  --jq '.runners[] | {id, name, os, status, busy, labels: [.labels[].name]}'
```

### macOS Runner (`evon-m2max-macos`)
```bash
cd "$HOME/work/evonmaxinfer/runners/macos"
./svc.sh status
# Restart if needed:
./svc.sh stop && ./svc.sh start
```
Ensure `$HOME/work/evonmaxinfer/runners/macos/.env` includes `$HOME/.cargo/bin` on `PATH` (`.github/workflows/ci.yml` and `.github/workflows/release.yml` also append it to `$GITHUB_PATH`).

### Linux ARM64 Tart VM Runner (`evon-m2max-linux`)
```bash
# VM status on macOS host:
launchctl print "gui/$(id -u)/org.evonmaxinfer.ci-linux-vm" | head -n 20
tart list | grep evonmaxinfer-linux-vm

# Runner service status inside VM:
tart exec evonmaxinfer-linux-vm sudo systemctl status \
  actions.runner.flyinweb-evonmaxinfer.evon-m2max-linux.service --no-pager

# Restart guest runner service:
tart exec evonmaxinfer-linux-vm sudo systemctl restart \
  actions.runner.flyinweb-evonmaxinfer.evon-m2max-linux.service
```

## 4. Re-registering From Scratch (If Needed)

- Never print or commit tokens returned by `gh api -X POST repos/flyinweb/evonmaxinfer/actions/runners/registration-token --jq .token`.
- macOS runner labels: `--name evon-m2max-macos --labels evon-local,metal --unattended --replace`.
- Linux VM runner labels: `--name evon-m2max-linux --labels evon-local,vm --unattended --replace`, installed with `sudo ./svc.sh install runner`.
- Keep this VM separate from any other repository's Tart base image or runner services.

## 5. Local CI Checks (Offline Parity)

Before requesting any push/PR, run the full local CI equivalent:
```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo fmt --all -- --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps
mkdir -p target/metal-check
for f in crates/evon-metal/shaders/*.metal; do
  base=$(basename "$f" .metal)
  xcrun -sdk macosx metal -std=metal3.2 -Wall -Wextra -Werror -c "$f" -o "target/metal-check/$base.air"
done
```
