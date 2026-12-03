import hashlib
import tempfile
import unittest
from pathlib import Path

from enrich_sbom import enrich


class EnrichSbomTests(unittest.TestCase):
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
