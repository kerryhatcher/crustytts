#!/usr/bin/env python3
"""Fail closed when evaluating the temporary inactive ZIP exception."""

import argparse
import datetime
import json
import re
import subprocess
import sys
from pathlib import Path

EXPIRY = datetime.date(2027, 1, 4)
SOURCE = "registry+https://github.com/rust-lang/crates.io-index"
RUSTSEC = {
    "RUSTSEC-2026-0367", "RUSTSEC-2026-0368", "RUSTSEC-2026-0369",
    "RUSTSEC-2026-0429", "RUSTSEC-2026-0545", "RUSTSEC-2026-0546",
    "RUSTSEC-2026-0547", "RUSTSEC-2026-0548",
}
TRIVY_IDS = {
    "CVE-2026-115905", "CVE-2026-115906", "CVE-2026-115907",
    "CVE-2026-115908", "CVE-2026-115909",
    "GHSA-vv5m-jxxh-4627", "GHSA-4v9h-p7m9-rh26", "GHSA-4684-h2q9-2vcp",
} | RUSTSEC
CHAIN = [
    ("zip", "7.4.0"), ("candle-core", "0.9.2"),
    ("burn-candle", "0.19.1"), ("burn", "0.19.1"),
    ("harper-pos-utils", "3.2.0"), ("harper-brill", "3.2.0"),
    ("crustytts-harper", "0.4.1"), ("crustytts-spellcheck", "0.4.1"),
    ("crustytts", "0.4.1"),
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_expiry(today):
    require(today <= EXPIRY, f"ZIP exception expired after {EXPIRY}; review issue #13")


def check_chain(metadata):
    packages = metadata["packages"]
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    ids = []
    for name, version in CHAIN:
        matches = [p for p in packages if p["name"] == name and p["version"] == version]
        require(len(matches) == 1, f"expected exactly one {name} {version}")
        package = matches[0]
        expected_source = None if name.startswith("crustytts") else SOURCE
        require(package["source"] == expected_source, f"unexpected source for {name}")
        ids.append(package["id"])
    require(all(item in nodes for item in ids), "dependency chain missing from resolve graph")
    for child, expected_parent in zip(ids[:-1], ids[1:]):
        parents = {node["id"] for node in nodes.values() if child in node["dependencies"]}
        require(parents == {expected_parent}, f"unexpected reverse dependencies of {child}: {parents}")


def check_tree(tree):
    require(bool(tree.strip()), "cargo tree produced no output")
    require(not re.search(r"(?m)^zip v7\.4\.0(?:\s|$)", tree), "zip 7.4.0 is active in a workspace build graph")


def check_audit(report):
    vulnerabilities = report["vulnerabilities"]
    records = vulnerabilities["list"]
    require(vulnerabilities["count"] == len(records), "inconsistent audit vulnerability count")
    require(bool(vulnerabilities["found"]) == bool(records), "inconsistent audit vulnerability status")
    for entry in records:
        package = entry["package"]
        require(entry["advisory"]["id"] in RUSTSEC and package["name"] == "zip"
                and package["version"] == "7.4.0" and package["source"] == SOURCE,
                f"unexcepted audit finding: {entry['advisory']['id']} {package['name']} {package['version']}")


def check_trivy(report):
    require(report["SchemaVersion"] == 2 and isinstance(report.get("Results"), list), "invalid or incomplete Trivy report")
    require(any(result.get("Target") == "Cargo.lock" and result.get("Type") == "cargo"
                for result in report["Results"]), "Trivy did not report the Cargo.lock scan")
    for result in report["Results"]:
        require(not result.get("Secrets"), f"Trivy found secrets in {result['Target']}")
        require(not result.get("Misconfigurations"), f"unexpected Trivy misconfiguration in {result['Target']}")
        for finding in result.get("Vulnerabilities", []):
            require(result["Target"] == "Cargo.lock" and result.get("Type") == "cargo"
                    and finding["PkgName"] == "zip" and finding["InstalledVersion"] == "7.4.0"
                    and finding["VulnerabilityID"] in TRIVY_IDS,
                    f"unexcepted Trivy finding: {finding['VulnerabilityID']} in {result['Target']}")


def command(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True).stdout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scanner", choices=("audit", "trivy"))
    parser.add_argument("report", type=Path, help="path to retain the unfiltered JSON report")
    args = parser.parse_args()
    try:
        if args.scanner == "audit":
            result = subprocess.run(["cargo", "audit", "--json"], capture_output=True, text=True, check=False)
            args.report.write_text(result.stdout, encoding="utf-8")
            if result.stderr:
                sys.stderr.write(result.stderr)
            report = json.loads(result.stdout)
            require(result.returncode in (0, 1), "cargo audit failed to run")
            require(result.returncode == int(report["vulnerabilities"]["found"]), "cargo audit failed or returned inconsistent status")
            check_audit(report)
        else:
            report = json.loads(args.report.read_text(encoding="utf-8"))
            check_trivy(report)
        check_expiry(datetime.datetime.now(datetime.timezone.utc).date())
        check_chain(json.loads(command("cargo", "metadata", "--locked", "--all-features", "--format-version", "1")))
        for features in ([], ["--no-default-features"], ["--all-features"]):
            check_tree(command("cargo", "tree", "--workspace", "--locked", "--target", "all", "--edges", "normal,build,dev", "--prefix", "none", "--format", "{p}", *features))
        print(f"{args.scanner}: only documented inactive ZIP findings, if any; raw report: {args.report}")
    except (KeyError, TypeError, ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"security check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
