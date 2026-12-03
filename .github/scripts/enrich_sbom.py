#!/usr/bin/env python3
"""Add known release information to a cargo-cyclonedx 1.6 BOM."""

import argparse
import hashlib
import json
from pathlib import Path


def enrich(bom: dict, binary: Path) -> dict:
    metadata = bom.setdefault("metadata", {})
    metadata["authors"] = [{"name": "Kerry Hatcher"}]
    metadata["lifecycles"] = [{"phase": "post-build"}]
    component = metadata["component"]
    component["supplier"] = {"name": "Kerry Hatcher"}
    with binary.open("rb") as binary_file:
        digest = hashlib.file_digest(binary_file, "sha256").hexdigest()
    component["hashes"] = [{"alg": "SHA-256", "content": digest}]
    metadata.setdefault("properties", []).append(
        {
            "name": "crustytts:sbom:known-unknowns",
            "value": (
                "Cargo metadata does not fully enumerate compiler-provided code, "
                "system libraries, or downloaded ONNX Runtime components. "
                "Some upstream component supplier identities are unavailable."
            ),
        }
    )
    return bom


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bom", type=Path)
    parser.add_argument("binary", type=Path)
    args = parser.parse_args()
    with args.bom.open(encoding="utf-8") as file:
        bom = json.load(file)
    with args.bom.open("w", encoding="utf-8") as file:
        json.dump(enrich(bom, args.binary), file, indent=2)
        file.write("\n")


if __name__ == "__main__":
    main()
