#!/usr/bin/env python3
"""Generate the MPL source notice from locked Cargo metadata on stdin."""

import argparse
import json
import re
import sys
from pathlib import Path


def notice(metadata: dict) -> str:
    components = []
    for package in metadata["packages"]:
        if not re.search(r"\bMPL-2\.0\b", package.get("license") or ""):
            continue
        if package.get("source") != "registry+https://github.com/rust-lang/crates.io-index":
            raise ValueError(f"Unsupported MPL source for {package['name']}")
        name, version = package["name"], package["version"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not re.fullmatch(r"[A-Za-z0-9.+_-]+", version):
            raise ValueError("Invalid package name or version")
        components.append((name, version))
    lines = [
        "Third-party Mozilla Public License 2.0 components", "",
        "The following components are distributed under the Mozilla Public License 2.0.",
        "The license text is included as MPL-2.0.txt in release archives.",
        "The source archives are the unmodified crate releases identified below.",
        "This list includes all MPL components in the locked all-features workspace graph.", "",
    ]
    lines.extend(f"{name} {version}: https://crates.io/api/v1/crates/{name}/{version}/download" for name, version in sorted(components))
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify NOTICE-THIRD-PARTY.txt")
    args = parser.parse_args()
    text = notice(json.load(sys.stdin))
    if args.check:
        if Path("NOTICE-THIRD-PARTY.txt").read_text(encoding="utf-8") != text:
            parser.error("third-party notices are stale; regenerate from Cargo metadata")
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
