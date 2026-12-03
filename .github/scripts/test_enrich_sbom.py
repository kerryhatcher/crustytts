import hashlib
import tempfile
import unittest
from pathlib import Path

from enrich_sbom import confined_path, enrich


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


if __name__ == "__main__":
    unittest.main()
