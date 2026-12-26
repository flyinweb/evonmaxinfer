# GitHub Actions CI/CD Migration Guide (M1 Max → M2 Max)

This guide documents how to migrate the self-hosted GitHub Actions CI/CD setup for `flyinweb/evonmaxinfer` from the previous Apple M1 Max machine to the new Apple M2 Max machine.

> **Important**: Never commit runner registration tokens, personal paths, or secrets into the repository.

## 1. Current Runner Inventory (Audited via `gh api`)

| ID | Runner Name | OS / Arch | Labels | Current Status | Notes |
| :---: | :--- | :--- | :--- | :---: | :--- |
| `2` | `evon-linux-vm` | Linux ARM64 | `self-hosted`, `Linux`, `ARM64`, `evon-local`, `vm` | `online` | Used by `check-linux` in `.github/workflows/ci.yml` |
| `3` | `evon-m1max-macos` | macOS ARM64 | `self-hosted`, `ARM64`, `evon-local`, `macOS`, `metal` | `offline` | Old M1 Max runner; replace with `evon-m2max-macos` |

### Workflows That Require **Zero** Host Migration
- `.github/workflows/bench-gate.yml` (`ubuntu-latest`) — manifest & Python syntax checks run on GitHub-hosted runners.
- `.github/workflows/release.yml` (`macos-latest`) — tagged release packaging runs on GitHub-hosted runners.
- `.github/workflows/ci.yml` (`check-linux-fork-pr`, `ubuntu-latest`) — safe fork PR check runs on GitHub-hosted runners.

## 2. Registering the New M2 Max macOS Runner (`evon-m2max-macos`)

Prerequisites (verified on this M2 Max):
- `gh` authenticated to GitHub with `repo` / `workflow` scopes (`gh auth status`)
- Rust toolchain installed in `$HOME/.cargo/bin` (`rustc --version`, `cargo --version`)
- Xcode Metal toolchain installed (`xcrun -sdk macosx -f metal`)

Steps:
1. Create a dedicated directory outside the git repository:
   ```bash
   mkdir -p "$HOME/actions-runner-evon" && cd "$HOME/actions-runner-evon"
   ```
2. Download and extract the latest `actions-runner-osx-arm64-*.tar.gz` release from `https://github.com/actions/runner/releases`:
   ```bash
   VERSION=$(gh api repos/actions/runner/releases/latest --jq .tag_name | sed 's/^v//')
   curl -fsSL -o "actions-runner-osx-arm64-${VERSION}.tar.gz" \
     "https://github.com/actions/runner/releases/download/v${VERSION}/actions-runner-osx-arm64-${VERSION}.tar.gz"
   tar -xzf "actions-runner-osx-arm64-${VERSION}.tar.gz"
   ```
3. Obtain a short-lived registration token:
   ```bash
   TOKEN=$(gh api -X POST repos/flyinweb/evonmaxinfer/actions/runners/registration-token --jq .token)
   ```
4. Register the runner with matching labels (`evon-local`, `metal`):
   ```bash
   ./config.sh \
     --url https://github.com/flyinweb/evonmaxinfer \
     --token "$TOKEN" \
     --name evon-m2max-macos \
     --labels evon-local,metal \
     --unattended
   ```
5. Ensure `.env` inside the runner directory includes `$HOME/.cargo/bin` (in addition to the `$GITHUB_PATH` step in `.github/workflows/ci.yml`):
   ```bash
   echo "PATH=$HOME/.cargo/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin" >> .env
   ```
6. Install and start the macOS LaunchAgent service:
   ```bash
   ./svc.sh install
   ./svc.sh start
   ./svc.sh status
   ```
7. Verify the new runner is `online` and retire the old offline `evon-m1max-macos` (`id: 3`):
   ```bash
   gh api repos/flyinweb/evonmaxinfer/actions/runners --jq '.runners[] | {id, name, status, labels: [.labels[].name]}'
   gh api -X DELETE repos/flyinweb/evonmaxinfer/actions/runners/3
   ```

## 3. Decision Fork for `check-linux` (`evon-linux-vm`, `id: 2`)

Choose one option depending on where `evon-linux-vm` is physically hosted:

- **Option A — Keep `evon-linux-vm` as-is**: If the Linux ARM64 VM stays running externally or on your LAN, no workflow changes are needed.
- **Option B — Migrate off `evon-linux-vm` (if it lived on the old M1 Max)**:
  - **Sub-option B1 (simplest, recommended if zero local VM desired)**: Switch `check-linux` in `.github/workflows/ci.yml` to `runs-on: ubuntu-latest` and add `dtolnay/rust-toolchain@stable` (with `rustfmt, clippy`) and `Swatinem/rust-cache@v2`, matching `check-linux-fork-pr`.
  - **Sub-option B2 (local Linux ARM64 VM on M2 Max)**: Install OrbStack or Lima on the M2 Max, create a Linux ARM64 VM with Rust (`rustfmt`, `clippy`), register a new runner with `--labels evon-local,vm`, and retire the old `evon-linux-vm` (`id: 2`).

## 4. Local CI Checks (Offline Parity)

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
  xcrun -sdk macosx metal -std=metal3.2 -Wall -Wextra -c "$f" -o "target/metal-check/$base.air"
done
```
