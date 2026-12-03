# crustytts

Text-to-speech notifications for AI coding agents using Kokoro ONNX TTS.

## Downloads

| Platform | Architecture | Archive |
|---|---|---|
| Linux | x86_64 | `crustytts-x86_64-unknown-linux-gnu.tar.gz` |
| macOS | Apple Silicon | `crustytts-aarch64-apple-darwin.tar.gz` |
| Windows | x86_64 | `crustytts-x86_64-pc-windows-msvc.zip` |

Download `SHA256SUMS` along with the archives and verify them on Linux with
`sha256sum --ignore-missing -c SHA256SUMS`. Verify an archive's GitHub build
provenance with `gh attestation verify <archive> --repo kerryhatcher/crustytts`.
Each target also has a CycloneDX dependency SBOM (`.cdx.json`) and the binary
contains dependency metadata readable by `cargo audit bin`. The SBOM records
the binary hash and identifies known gaps, including system libraries and
downloaded ONNX Runtime components.

## Usage

On Linux and macOS, extract the archive and enter its directory:

```bash
tar xzf crustytts-*.tar.gz
cd crustytts-<target-triple>
./crustytts --setup
```

On Windows, install the Microsoft Visual C++ Redistributable for x64, extract
the ZIP, and run `crustytts.exe --setup` from the extracted files' directory.

See [README.md](https://github.com/kerryhatcher/crustytts#readme) for full documentation.
