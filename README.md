<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/header-dark.svg">
    <img src="assets/header.svg" alt="crustytts: local text-to-speech for AI coding agents" width="720">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/kerryhatcher/crustytts/actions/workflows/ci.yml"><img src="https://github.com/kerryhatcher/crustytts/actions/workflows/ci.yml/badge.svg" alt="CI status"></a>
  <img src="https://img.shields.io/badge/version-0.4.0-2F5D46" alt="Version 0.4.0">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-6B8F4E" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/rust-2021-6B4F3A" alt="Rust 2021 edition">
  <img src="https://img.shields.io/badge/runs-100%25%20local-D4A24C" alt="Runs 100% local">
</p>

**crustytts** is a Rust Stop hook for Claude Code and Codex that summarizes
each finished response with a local Ollama model and speaks it aloud with
Kokoro neural TTS. No Python, no cloud services, no API keys.

<p align="center">
  <img src="assets/logo.svg" alt="crustytts pine tree logo" width="96">
</p>

## 🌲 Features

- **🔒 Fully local** — Ollama for summaries, Kokoro-82M on ONNX Runtime for voice
- **⚡ Returns in milliseconds** — the hook spawns a detached child, so your
  terminal never waits on speech
- **🪝 Claude Code and Codex** — one binary, two Stop hook setups
- **🗣️ Careful pronunciation** — heteronyms resolve by grammatical role
  ("I read it yesterday" vs "I will read it")
- **🔤 Never silently drops words** — unknown words are spelled out
- **🧩 Modular** — thirteen focused crates in one Cargo workspace
- **🔌 Open Plugins package** — hooks, a skill, a slash command and an agent
  in [`plugin/`](plugin/)

## 🚀 Quick Start

```bash
git clone https://github.com/kerryhatcher/crustytts
cd crustytts
cargo install --path .
just setup                      # Claude Code Stop hook
just say "Hello, I am ready."   # hear it
```

For Codex, run `crustytts --setup-codex` instead of `just setup`.

## 📑 Table of Contents

- [Why](#-why)
- [Installation](#-installation)
- [Usage](#-usage)
- [Configuration](#-configuration)
- [How it works](#-how-it-works)
- [Plugin](#-plugin)
- [Crates](#-crates)
- [Contributing](#-contributing)
- [License](#-license)

## 🌱 Why

Coding agents finish work while you are in another window. A short spoken
summary tells you the turn is done and what happened, without reading a
transcript. crustytts does this on your own machine, so nothing you work on
leaves it.

## 📦 Installation

**Prerequisites**

| Requirement | Notes |
|---|---|
| Rust toolchain | See `rust-toolchain.toml` |
| [`just`](https://github.com/casey/just) | Runs the setup recipes |
| Kokoro ONNX model | `onnx-community/Kokoro-82M-v1.0-ONNX` from HuggingFace, auto-detected |
| [Ollama](https://ollama.com) | Must be running locally for the summary hook. Defaults: `qwen3:8b` to summarize, `qwen3:0.6b` to spellcheck |
| `aplay` (ALSA) | Audio output on Linux (not needed with `--output`) |
| `cmake` and a C compiler | Build the bundled libopus used for Ogg output |

**From source**

```bash
cargo install --path .   # or: just install
```

## 🎧 Usage

```bash
just say "Your text here"                  # speak text, skip transcript + Ollama
just run                                   # run the hook in the foreground
just setup                                 # configure the Claude Code hook
just setup-codex                           # add the Codex hook, keep existing hooks
just build                                 # release build only
```

Try the pipeline stages directly:

```bash
crustytts --spellcheck "Some text with typos"
crustytts --proof "Text to proofread"      # show preprocessing and spelling results
crustytts --transcript chat.jsonl --cwd /path/to/project
```

Harper grammar suggestions in `--proof` are optional. Build with `cargo build --release --features harper` to enable them; the default build reports that grammar suggestions are unavailable. The `crustytts-spellcheck` library also exposes Harper through its `harper` feature (or `full`).

Write speech to a file instead of playing it. The format comes from the extension (`.wav` or `.ogg`):

```bash
crustytts --say --output speech.wav "Your text here"
crustytts --say --output speech.ogg --ogg-bitrate 48 "Your text here"
```

`--ogg-bitrate` sets the Opus bitrate in kbit/s and defaults to 64 kbit/s.

To speak text that begins with `--`, put `--` before it:

```bash
crustytts --say -- --verbose
```

`--setup-codex` merges a `Stop` handler into `$CODEX_HOME/hooks.json`
(`~/.codex/hooks.json` when unset) and keeps existing handlers. Start a new
Codex session, run `/hooks`, and trust the new hook before it can run.

## 🔧 Configuration

| Variable | Default | Description |
|---|---|---|
| `CLAUDE_TTS_VOICE` | `af_heart` | Kokoro voice ID |
| `CLAUDE_TTS_LLM` | `qwen3:8b` | Ollama model for summarization |
| `CLAUDE_TTS_SPELLCHECK_LLM` | `qwen3:0.6b` | Ollama model for spellcheck |
| `CRUSTYTTS_VOICE` | auto-detected | Path to the voice `.bin` file |
| `CRUSTYTTS_ONNX_MODEL` | auto-detected | Path to the Kokoro `.onnx` file |

## 🔬 How it works

1. **Hook** — the agent's Stop event fires crustytts.
2. **Read** — Claude Code gives a transcript path. Codex gives
   `last_assistant_message`. CherryPi's unified log is filtered by `--cwd`.
3. **Detach** — the first process writes the control JSON, spawns a
   `--background` child and exits.
4. **Summarize** — a local Ollama model condenses the last exchange.
5. **Speak** — text is cleaned, phonemized, synthesized by Kokoro and played
   through `aplay`.

<details>
<summary>Pronunciation pipeline</summary>

```
Text → ChatSpeak Normalizer → Sentence Normalizer → Codespell
     → Spellchecker → Phonemizer (Misaki 90k dict + POS tagging)
     → Kokoro Tokenizer → Kokoro ONNX → Audio
```

</details>

## 🔌 Plugin

[`plugin/`](plugin/) is an [Open Plugins](https://open-plugins.com/) package
that Claude Code, CherryPi and other conformant tools can load.

| Component | Purpose |
|---|---|
| Stop hook | Summarize the last exchange and speak it |
| Session End hook | Same pipeline when a session ends |
| TTS skill | Teaches the agent what crustytts can do |
| `/crustytts:speak` | Speak arbitrary text |
| TTS Speaker agent | Sub-agent for TTS announcements |

```bash
claude --plugin-dir ./plugin
cherrypi --plugin-dir ./plugin
just check-plugin    # validate the manifest and hooks
```

## 🧱 Crates

| Crate | Role |
|---|---|
| `crustytts-core` | Traits: Synthesizer, Tokenizer, AudioSink, ProofingPipeline |
| `crustytts-kokoro` | Kokoro ONNX TTS engine |
| `crustytts-tokenizer` | Kokoro phoneme tokenizer |
| `crustytts-phonemize` | Misaki phonemizer with OOV LLM fallback |
| `crustytts-voice` | Voice embedding loader |
| `crustytts-sink` | Audio playback via `aplay`, and file output (WAV, Ogg/Opus) |
| `crustytts-normalize` | Text normalization |
| `crustytts-sentence` | Sentence boundary detection |
| `crustytts-summarize` | LLM summarization client |
| `crustytts-spellcheck` | Spellchecker with optional Ollama provider |
| `crustytts-codespell` | Codespell dictionary integration |
| `crustytts-chatspeak` | Chat-speak abbreviation expansion |
| `crustytts-gec` | Grammar error correction |

Pronunciation fixes in progress are tracked in [TARGETS.md](TARGETS.md).

## 🤝 Contributing

Issues and pull requests are welcome at
[kerryhatcher/crustytts](https://github.com/kerryhatcher/crustytts/issues).
Build with `cargo build --release` and run `cargo test --workspace` before
you open a PR.

## Code analysis

CodeRabbit reviews use the repository's `.coderabbit.yaml`; enable the CodeRabbit GitHub app for this repository to receive reviews.

The SonarQube Cloud workflow uses secretless authentication to analyze pushes to `main` and same-repository pull requests. Fork pull requests are skipped because they cannot request the required OIDC token. The repository must be bound to its SonarQube Cloud project, GitHub Actions must be selected as the analysis method, and an organization administrator must enable secretless analysis for GitHub Actions in SonarQube Cloud. The workflow defaults to the EU region.

Run `just ci` for formatting, strict Clippy, all-feature workspace tests (requires `cargo-nextest`), and documentation. Run `just test-workspace` for the tests using Cargo's test runner, `just audit` for RustSec advisories, and `just deny` for the dependency policy (requires `cargo-audit` and `cargo-deny`). The security checks currently report outstanding dependency advisories and policy violations. CI and release builds use the committed lockfile. The minimum supported Rust version and development toolchain are 1.100.0; changes to this baseline should be verified in CI before updating it. Dependency resolution uses a seven-day publication-age delay.

`just vet` checks dependency audits using `cargo-vet`; the initial audit backlog remains unresolved. Imported third-party audits are recorded in `supply-chain/imports.lock`; no blanket exemptions have been granted.

`bessemer` checks the repository against rusty-dev's level 3 CLI profile. Its configuration checks do not replace the live security and test gates.

Release automation is inactive until `RELEASE_APP_CLIENT_ID` is set. Before setting it, install a GitHub App with repository contents and pull request write access, store its private key as the `RELEASE_APP_PRIVATE_KEY` Actions secret, create the `release` environment, and register `.github/workflows/release-plz.yml` with that environment as a trusted publisher for every crate on crates.io. The app creates release pull requests and tags; tag pushes trigger the archive workflow. No long-lived crates.io token is used.

## 📄 License

Licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.

## 🙏 Acknowledgements

- [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) for the voice model
- [Misaki](https://github.com/hexgrad/misaki) for the pronunciation dictionary
- [ONNX Runtime](https://onnxruntime.ai/) via the [`ort`](https://crates.io/crates/ort) crate
- [Ollama](https://ollama.com) for local LLM serving
