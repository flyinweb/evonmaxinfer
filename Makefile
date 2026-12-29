.PHONY: fmt fmt-fix clippy test test-gpu test-gguf-real doc metal-check build check ci

fmt:
	cargo fmt --all -- --check

fmt-fix:
	cargo fmt --all

clippy:
	cargo clippy --workspace --all-targets -- -D warnings

test:
	cargo test --workspace

test-gpu:
	cargo test -p evon-metal -- --nocapture

test-gguf-real:
	@test -n "$(EVON_MODEL_DIR)" || (echo "ERROR: set EVON_MODEL_DIR=/path/to/iq1-research-v1" && exit 1)
	EVON_MODEL_DIR="$(EVON_MODEL_DIR)" cargo test -p evon-gguf -- --ignored --nocapture

doc:
	RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps

metal-check:
	@if [ "$$(uname -s)" = "Darwin" ] && xcrun -sdk macosx -f metal >/dev/null 2>&1; then \
		mkdir -p target/metal-check; \
		for f in crates/evon-metal/shaders/*.metal; do \
			base=$$(basename "$$f" .metal); \
			echo "Compiling $$f..."; \
			xcrun -sdk macosx metal -std=metal3.2 -Wall -Wextra -Werror -c "$$f" -o "target/metal-check/$$base.air"; \
		done; \
		echo "All Metal shaders compiled cleanly."; \
	else \
		echo "Metal compiler unavailable on this host; skipping shader compile check."; \
	fi

build:
	cargo build --workspace --release

check: fmt clippy test

ci: fmt clippy test doc metal-check
