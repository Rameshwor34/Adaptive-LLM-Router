import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from router_lab import difficulty as d


class OutputSafetyTests(unittest.TestCase):
    def test_missing_second_parent_creates_neither_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / "out.jsonl", root / "missing" / "out.jsonl"
            cmd = [sys.executable, "-m", "router_lab.difficulty", "score", str(root / "model"), str(root / "val"), str(root / "test"), str(first), str(second)]
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("output parent directory missing", result.stderr)
            self.assertFalse(first.exists())
            self.assertFalse(second.exists())

    def test_second_open_failure_warns_partial_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model, val, test, first, second = [root / name for name in ("model.json", "val.jsonl", "test.jsonl", "v.jsonl", "t.jsonl")]
            train = [{"id": "a", "prompt": "train one", "small_correct": 1}, {"id": "b", "prompt": "train two", "small_correct": 0}]
            model.write_text(json.dumps(d.fit(train, "0" * 64)), encoding="utf-8")
            val.write_text(json.dumps({"id": "v", "prompt": "validation"}) + "\n", encoding="utf-8")
            test.write_text(json.dumps({"id": "t", "prompt": "test prompt"}) + "\n", encoding="utf-8")
            original = Path.open
            def failing_open(path, *args, **kwargs):
                if path == second and args and args[0] == "x":
                    raise PermissionError("simulated")
                return original(path, *args, **kwargs)
            argv = ["difficulty", "score", *map(str, (model, val, test, first, second))]
            with patch.object(sys, "argv", argv), patch.object(Path, "open", failing_open):
                with self.assertRaisesRegex(OSError, "may be incomplete"):
                    d.main()
            self.assertTrue(first.exists())
            self.assertEqual(first.read_bytes(), b"")
            self.assertFalse(second.exists())


if __name__ == "__main__":
    unittest.main()
