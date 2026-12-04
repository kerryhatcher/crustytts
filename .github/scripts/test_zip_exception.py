import copy
import datetime
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import zip_exception as guard


class ZipExceptionTests(unittest.TestCase):
    def setUp(self):
        self.package = {"name": "zip", "version": "7.4.0", "source": guard.SOURCE}
        self.audit = {"vulnerabilities": {"count": 1, "found": True, "list": [
            {"advisory": {"id": "RUSTSEC-2026-0548"}, "package": self.package}
        ]}}
        self.trivy = {"SchemaVersion": 2, "Results": [{"Target": "Cargo.lock", "Type": "cargo", "Vulnerabilities": [
            {"PkgName": "zip", "InstalledVersion": "7.4.0", "VulnerabilityID": "CVE-2026-115905"}
        ]}]}
        self.metadata = {"packages": [], "resolve": {"nodes": []}}
        for i, (name, version) in enumerate(guard.CHAIN):
            self.metadata["packages"].append({"id": name, "name": name, "version": version,
                                               "source": None if name.startswith("crustytts") else guard.SOURCE})
            self.metadata["resolve"]["nodes"].append({"id": name, "dependencies": [guard.CHAIN[i - 1][0]] if i else []})

    def test_audit_allows_only_the_specific_findings(self):
        guard.check_audit(self.audit)
        for field, value in [("id", "RUSTSEC-2099-0001"), ("version", "7.4.1"), ("source", "other")]:
            report = copy.deepcopy(self.audit)
            record = report["vulnerabilities"]["list"][0]
            (record["advisory"] if field == "id" else record["package"])[field] = value
            with self.assertRaises(ValueError):
                guard.check_audit(report)
        self.audit["vulnerabilities"]["count"] = 0
        with self.assertRaises(ValueError):
            guard.check_audit(self.audit)

    def test_trivy_rejects_secrets_other_vulnerabilities_and_missing_scans(self):
        guard.check_trivy(self.trivy)
        for change in ("secret", "id", "version", "target", "missing", "config"):
            report = copy.deepcopy(self.trivy)
            result = report["Results"][0]
            if change == "secret": result["Secrets"] = [{"RuleID": "secret"}]
            if change == "id": result["Vulnerabilities"][0]["VulnerabilityID"] = "CVE-2099-1234"
            if change == "version": result["Vulnerabilities"][0]["InstalledVersion"] = "8.6.0"
            if change == "target": result["Target"] = "other/Cargo.lock"
            if change == "missing": report["Results"] = []
            if change == "config": result["Misconfigurations"] = [{}]
            with self.subTest(change=change), self.assertRaises(ValueError):
                guard.check_trivy(report)

    def test_graph_and_expiry_fail_closed(self):
        guard.check_chain(self.metadata)
        guard.check_tree("crustytts v0.4.0\nzip v9.8.2\n")
        guard.check_expiry(guard.EXPIRY)
        with self.assertRaises(ValueError): guard.check_tree("crustytts v0.4.0\nzip v7.4.0\n")
        with self.assertRaises(ValueError): guard.check_tree("")
        with self.assertRaises(ValueError): guard.check_expiry(guard.EXPIRY + datetime.timedelta(days=1))
        self.metadata["resolve"]["nodes"][-1]["dependencies"].append("zip")
        with self.assertRaises(ValueError): guard.check_chain(self.metadata)

    def test_command_retains_report_and_checks_graphs(self):
        class Result:
            returncode = 1
            stdout = json.dumps(self.audit)
            stderr = ""
        def command(*args):
            return json.dumps(self.metadata) if args[1] == "metadata" else "crustytts v0.4.0\nzip v9.8.2\n"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "audit.json"
            with patch.object(sys, "argv", ["zip_exception.py", "audit", str(path)]), patch.object(guard.subprocess, "run", return_value=Result()), patch.object(guard, "command", side_effect=command), patch.object(guard, "check_expiry"), patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(guard.main(), 0)
            self.assertEqual(json.loads(path.read_text()), self.audit)
            path.write_text(json.dumps(self.trivy), encoding="utf-8")
            with patch.object(sys, "argv", ["zip_exception.py", "trivy", str(path)]), patch.object(guard, "command", side_effect=command), patch.object(guard, "check_expiry"), patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(guard.main(), 0)
            path.write_text("invalid", encoding="utf-8")
            with patch.object(sys, "argv", ["zip_exception.py", "trivy", str(path)]), patch("sys.stderr", new_callable=io.StringIO):
                self.assertEqual(guard.main(), 1)


if __name__ == "__main__":
    unittest.main()
