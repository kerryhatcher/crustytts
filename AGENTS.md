# Working in crustytts

This repository is a Rust workspace. Use the pinned toolchain and committed
lockfile. Keep changes scoped, preserve cross-platform support, and never commit
credentials or generated model assets.

- Run `just ci` for formatting, all-feature workspace tests, doctests, and docs.
- Run `just lint` for the workspace Clippy checks and `just audit` for RustSec.
- Use conventional pull request titles, such as `fix: handle empty input`.
- Keep the minimum Rust version, pinned toolchain, and CI versions in sync.
- Document the invariants behind any exception to the workspace safety lints.
