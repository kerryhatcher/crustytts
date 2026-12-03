# Release recovery

If a publish fails or times out, some crate versions may already be on
crates.io. Recover from the same tag as follows:

1. List each workspace crate and its exact version with
   `cargo metadata --no-deps --format-version 1`. Check each version on
   crates.io using its API or `cargo info <crate>@<version>`; record which
   versions are present and which are missing.
2. Check out the same tag and publish only the missing crates in dependency
   order with `cargo publish --locked -p <crate>`, repeating `-p <crate>` as
   needed. Wait for dependencies to become available before publishing their
   dependents.
3. Check crates.io again and confirm every workspace crate's exact version is
   present.
4. Create the GitHub Release manually for the same tag, using the successful
   build artifacts from that workflow run.

If recovery requires source changes, cut a new lockstep version and tag instead.
