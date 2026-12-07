"""Tests for the shared atomic JSON writer."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from atomic_json import write_json_atomic


class WriteJsonAtomicTests(unittest.TestCase):
    """Pins the shared atomic writer that the session state and the overnight book both rely on."""
    def test_write_json_atomic_publishes_whole_document_and_leaves_no_tmp(self) -> None:
        """A reader sees a whole document (durable or not) and no stray .tmp sibling is left behind, so a crash
        never publishes a half-written file.
        """
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "nested" / "doc.json"
            for durable in (True, False):
                elapsed = write_json_atomic(target, {"a": 1, "b": [1, 2]}, durable=durable)
                self.assertGreaterEqual(elapsed, 0.0)
                self.assertEqual(json.loads(target.read_text("utf-8")), {"a": 1, "b": [1, 2]})
            self.assertEqual([p.name for p in target.parent.iterdir()], ["doc.json"])


if __name__ == "__main__":
    unittest.main()
