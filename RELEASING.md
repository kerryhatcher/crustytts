# Release recovery

The owner must configure crates.io trusted publishing for each of the 14
workspace crates with repository `kerryhatcher/crustytts`, workflow file
`release.yml`, and environment `crates-io`. Until this is configured, the
workflow fails at the authentication step.

Version 0.4.0 and earlier versions have already been published to crates.io
by hand. A tag for an already published version will fail at the publish step;
the next release must bump the version.

If a publish fails or times out, some crate versions may already be on
crates.io. Recover from the same tag as follows:

1. Check out the failed tag. Use this checkout for all the following steps.
2. List each workspace crate and its exact version with
   `cargo metadata --no-deps --format-version 1`. Check each version on
   crates.io using the registry API, replacing `<crate>` and `<version>`:

   ```sh
   curl -sS -o /dev/null -w '%{http_code}\n' -A 'crustytts-release-review/1.0 (https://github.com/kerryhatcher/crustytts)' 'https://crates.io/api/v1/crates/<crate>/<version>'
   ```

   HTTP 200 means published; HTTP 404 means not published. Investigate any
   other response before proceeding. Record which versions are present and
   which are missing.
3. Publish only the missing crates in dependency
   order with `cargo publish --locked -p <crate>`, repeating `-p <crate>` as
   needed. Wait for dependencies to become available before publishing their
   dependents.
4. Run the same crates.io version API check above for every workspace crate's
   exact version and confirm each returns HTTP 200.
5. Create the GitHub Release manually for the same tag, using the successful
   build artifacts from that workflow run.

If recovery requires source changes, cut a new lockstep version and tag instead.
