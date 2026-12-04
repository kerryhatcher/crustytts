This crate is derived from harper-core 3.2.0 by the Harper contributors,
originally distributed at https://github.com/Automattic/harper under Apache-2.0.
The original release is available at https://crates.io/api/v1/crates/harper-core/3.2.0/download.

This fork upgrades the zip dependency to 9.x and propagates invalid entry-name
errors, renames the package, and applies formatting and Clippy fixes needed for
workspace checks. Its library name remains `harper_core` for compatibility.
