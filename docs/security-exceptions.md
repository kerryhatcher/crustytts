# Temporary security exceptions

## Inactive ZIP 7 in the lockfile

- **Owner:** repository maintainer (@kerryhatcher).
- **Review deadline:** 2027-01-04 UTC; the guard fails starting 2027-01-05.
- **Tracking and removal:** [issue #13](https://github.com/kerryhatcher/crustytts/issues/13). Remove this exception once the affected dependency leaves the lockfile or the chain changes; review sooner if advisories, dependencies, features, targets, or release process change.
- **Scope:** crates.io `zip` 7.4.0, reachable only through `candle-core 0.9.2 → burn-candle 0.19.1 → burn 0.19.1 → harper-pos-utils 3.2.0 → harper-brill 3.2.0 → crustytts-harper 0.4.1 → crustytts-spellcheck 0.4.1 → crustytts 0.4.1`. The eight RustSec IDs and equivalent scanner identifiers are enumerated in `.github/scripts/zip_exception.py`.

The affected crate is present in Cargo's lockfile and metadata, but is absent from workspace default, no-default and all-feature build graphs across the all-target union. The guard checks these graphs, the exact reverse dependency chain and sources, report contents, and deadline on every invocation. Any active `zip 7.4.0`, unexpected parent, missing evidence, scanner failure, unexpected vulnerability, or Trivy secret finding fails the check. The full unfiltered `cargo audit` report is retained as a CI artifact; Trivy's unfiltered report is retained after a successful check (reports with detected secrets are not uploaded). `cargo deny` remains independent.

This exception applies only to these workspace builds. Cargo features are unified by the consuming application, so another consumer can enable Burn's Candle feature and activate the vulnerable package. It is not a safety claim about those consumers or an exception for the published `crustytts-spellcheck 0.4.0`, which has a separate vulnerable ZIP 8 path. Do not apply it to other projects or package versions.

For local verification, `just audit` writes the unfiltered JSON report to standard output and applies the guard. `cargo audit` remains available for the unfiltered failing result. The guarded CI scan does not establish which dependencies are present in a final executable; retain release build evidence and verify shipped artifacts independently before making that claim.

## Cargo-vet bootstrap baseline

PR #9 introduces cargo-vet with imported audits and temporary exemptions for dependencies that lack sufficient audit evidence. The exemption list is versioned, with separate `safe-to-run` and `safe-to-deploy` criteria. `cargo vet --locked` continues to require audit evidence for dependency versions outside that baseline. The repository owner, @kerryhatcher, owns review of the remaining exemptions. CI fails after January 4, 2027 while any of these exemptions remain.

## Yanked pin-project-lite releases

On December 4, 2026, `0.2.19` was the only non-yanked version that met the workspace's dependency requirements. The lockfile update used a one-time publication-age override for that exact version. The workspace retains its seven-day minimum for normal resolution. The API compatibility checker resolves disposable dependency graphs independently and does not modify the workspace lockfile.
