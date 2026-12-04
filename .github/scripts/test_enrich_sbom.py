import hashlib
import json
import tempfile
import zipfile
from unittest.mock import patch

import add_windows_dll
import unittest
from pathlib import Path

from enrich_sbom import confined_path, enrich, main


class EnrichSbomTests(unittest.TestCase):
    def test_rejects_paths_outside_workspace(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "workspace"
            root.mkdir()
            outside = Path(directory) / "outside"
            outside.write_text("data", encoding="utf-8")
            with self.assertRaises(ValueError):
                confined_path(root / ".." / "outside", root)
            inside = root / "artifact"
            inside.write_text("data", encoding="utf-8")
            self.assertEqual(confined_path(inside, root), inside.resolve())

    def test_records_binary_digest_and_keeps_dependencies(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "crustytts"
            binary.write_bytes(b"release artifact")
            bom = {
                "metadata": {"component": {"name": "crustytts"}},
                "components": [{"name": "dependency"}],
                "dependencies": [{"ref": "crustytts", "dependsOn": ["dependency"]}],
            }
            result = enrich(bom, binary)
            digest = hashlib.sha256(b"release artifact").hexdigest()
            self.assertEqual(result["metadata"]["component"]["hashes"][0]["content"], digest)
            self.assertEqual(result["components"], [{"name": "dependency"}])
            self.assertEqual(result["dependencies"][0]["dependsOn"], ["dependency"])
            self.assertIn("known-unknowns", result["metadata"]["properties"][0]["name"])

    def test_command_updates_sbom_in_workspace(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as directory:
            root = Path(directory)
            bom = root / "bom.json"
            binary = root / "binary"
            bom.write_text(json.dumps({"metadata": {"component": {"name": "crustytts"}}}), encoding="utf-8")
            binary.write_bytes(b"binary")
            with patch("sys.argv", ["enrich_sbom.py", str(bom), str(binary)]):
                main()
            data = json.loads(bom.read_text(encoding="utf-8"))
            self.assertEqual(data["metadata"]["component"]["hashes"][0]["content"], hashlib.sha256(b"binary").hexdigest())

    def test_command_rejects_same_input_and_output(self):
        with tempfile.NamedTemporaryFile(dir=Path.cwd()) as file:
            with patch("sys.argv", ["enrich_sbom.py", file.name, file.name]):
                with self.assertRaises(SystemExit):
                    main()


class WindowsPackageTests(unittest.TestCase):
    def test_adds_library_next_to_executable_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "release.zip"
            dll = root / "DirectML.dll"
            dll.write_bytes(b"runtime")
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("crustytts.exe", b"executable")
            with patch("sys.argv", ["add_windows_dll.py", str(archive), str(dll)]):
                add_windows_dll.main()
                with self.assertRaises(SystemExit):
                    add_windows_dll.main()
            with zipfile.ZipFile(archive) as bundle:
                self.assertEqual(bundle.read("DirectML.dll"), b"runtime")

    def test_rejects_archive_without_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "release.zip"
            dll = root / "DirectML.dll"
            dll.write_bytes(b"runtime")
            with zipfile.ZipFile(archive, "w"):
                pass
            with patch("sys.argv", ["add_windows_dll.py", str(archive), str(dll)]):
                with self.assertRaises(SystemExit):
                    add_windows_dll.main()


if __name__ == "__main__":
    unittest.main()
