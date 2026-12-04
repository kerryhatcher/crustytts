# crustytts — Claude Code Stop hook TTS announcer

# Build and run a test invocation (foreground mode, no real transcript)
run:
    cargo run --release

# Speak arbitrary text directly (bypasses transcript + Ollama). Usage: just say "hello world"
say text:
    cargo run --release -- --say {{text}}

# Summarize and speak a CherryPi transcript. Usage: just transcript path cwd
transcript path cwd:
    cargo run --release -- --transcript {{path}} --cwd {{cwd}}

# Ensure crustytts is installed and up-to-date on PATH, then configure the hook.
# Writes "crustytts" (bare name) to settings.json so Claude Code resolves it via PATH.
setup: _ensure-installed
    cargo run --release -- --setup

# Preserve existing ~/.codex/hooks.json entries and add the Codex Stop hook.
setup-codex: _ensure-installed
    cargo run --release -- --setup-codex

# Install the binary to ~/.cargo/bin so it's on PATH
install: build
    cargo install --path .

# Build only
build:
    cargo build --locked --release

# Run the same formatting and workspace test checks used by CI.
ci: fmt lint test doc

fmt:
    cargo fmt --all -- --check
    python3 -m unittest discover -s .github/scripts -p 'test_*.py'

test:
    cargo test --locked --test proof_process
    cargo test --locked --no-default-features --test proof_process
    cargo nextest run --workspace --exclude crustytts-harper --all-features --locked
    cargo test -p crustytts-harper --all-features --locked --tests
    cargo test --workspace --doc --all-features --locked

test-workspace:
    cargo test --workspace --all-features --locked

lint:
    cargo clippy --workspace --all-targets --all-features --locked -- -D warnings

doc:
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked

audit:
    python3 .github/scripts/zip_exception.py audit

deny:
    cargo deny check

vet:
    cargo vet --locked

semver:
    CARGO_RESOLVER_INCOMPATIBLE_PUBLISH_AGE=allow cargo semver-checks --workspace --exclude crustytts-harper --all-features --baseline-rev origin/main

# Validate the Open Plugins manifest and plugin structure
check-plugin:
    @echo "=== Plugin Structure ==="
    @find plugin -type f | sort
    @echo
    @echo "=== Manifest ==="
    @python3 -c "import json; m=json.load(open('plugin/.plugin/plugin.json')); print(f'Name: {m[\"name\"]}'); print(f'Version: {m.get(\"version\",\"N/A\")}'); print(f'Description: {m.get(\"description\",\"N/A\")}')"
    @echo
    @echo "=== Hooks ==="
    @python3 -c "import json; h=json.load(open('plugin/hooks/hooks.json')); [print(f'  {e}: {a[\"type\"]} -> {a[\"command\"]}') for e,rs in h['hooks'].items() for r in rs for a in r['hooks']]"

# Validate JSON syntax of all config files
validate-plugin:
    @python3 -c "import json; json.load(open('plugin/.plugin/plugin.json')); print('\u2705 plugin.json')"
    @python3 -c "import json; json.load(open('plugin/hooks/hooks.json')); print('\u2705 hooks.json')"

# Link plugin into CherryPi's plugins directory for discovery
plugin-link:
    @mkdir -p ../CherryPi/plugins
    ln -sfn $(pwd)/plugin ../CherryPi/plugins/crustytts
    @echo "Linked plugin -> ../CherryPi/plugins/crustytts"

# Internal: install if missing or outdated
_ensure-installed:
    @if ! command -v crustytts >/dev/null 2>&1; then \
        echo "crustytts not found on PATH — installing..."; \
        just install; \
    elif [ target/release/crustytts -nt "$(command -v crustytts)" ]; then \
        echo "installed crustytts is older than current build — reinstalling..."; \
        just install; \
    else \
        echo "crustytts is up-to-date on PATH"; \
    fi
