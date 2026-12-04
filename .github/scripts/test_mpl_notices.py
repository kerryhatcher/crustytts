import contextlib
import io
import json
import sys
import tempfile
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import mpl_notices


class NoticeTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {"packages": [
            {"name": "example", "version": "1.2.3", "license": "MPL-2.0", "source": "registry+https://github.com/rust-lang/crates.io-index"},
            {"name": "other", "version": "1.0.0", "license": "MIT", "source": None},
        ]}

    def test_notice_identifies_sources(self):
        result = mpl_notices.notice(self.metadata)
        self.assertIn("https://crates.io/api/v1/crates/example/1.2.3/download", result)
        self.assertNotIn("other", result)

    def test_rejects_unknown_sources_and_invalid_names(self):
        package = self.metadata["packages"][0]
        package["source"] = "git+https://example.com/source"
        with self.assertRaises(ValueError):
            mpl_notices.notice(self.metadata)
        package["source"] = "registry+https://github.com/rust-lang/crates.io-index"
        package["name"] = "../invalid"
        with self.assertRaises(ValueError):
            mpl_notices.notice(self.metadata)

    def test_command_writes_and_checks_notice(self):
        with tempfile.TemporaryDirectory() as directory:
            previous_directory = Path.cwd()
            os.chdir(directory)
            try:
                notice_path = Path(directory) / "NOTICE-THIRD-PARTY.txt"
                output = io.StringIO()
                with patch.object(sys, "argv", ["mpl_notices.py"]), patch.object(sys, "stdin", io.StringIO(json.dumps(self.metadata))), contextlib.redirect_stdout(output):
                    mpl_notices.main()
                notice_path.write_text(output.getvalue(), encoding="utf-8")
                with patch.object(sys, "argv", ["mpl_notices.py", "--check"]), patch.object(sys, "stdin", io.StringIO(json.dumps(self.metadata))):
                    mpl_notices.main()
                notice_path.write_text("stale", encoding="utf-8")
                with patch.object(sys, "argv", ["mpl_notices.py", "--check"]), patch.object(sys, "stdin", io.StringIO(json.dumps(self.metadata))), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    mpl_notices.main()
            finally:
                os.chdir(previous_directory)


if __name__ == "__main__":
    unittest.main()
