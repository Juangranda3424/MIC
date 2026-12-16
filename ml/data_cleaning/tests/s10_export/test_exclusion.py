"""Export tests: the dataset card states what was excluded before training."""

from __future__ import annotations

import csv
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s10_export.cli import main

from .helpers import MANIFEST_COLUMNS, Materialized, write_json


class ExclusionCardTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Materialized(Path(self._tmp.name))

    def card(self, *extra: str) -> str:
        err = StringIO()
        argv = ["--dataset", str(self.data.dir), "--card-config", str(self.data.card), *extra]
        with redirect_stdout(StringIO()), redirect_stderr(err):
            self.assertEqual(main(argv), 0, err.getvalue())
        return (self.data.dir / "DATASET_CARD.md").read_text(encoding="utf-8")

    def test_excluded_videos_of_the_manifest_are_listed_by_reason(self):
        with self.data.manifest.open(newline="", encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        columns = [*MANIFEST_COLUMNS, "status", "exclusion_reason"]
        rows = [{**r, "status": "accepted", "exclusion_reason": ""} for r in rows]
        rows += [{**rows[0], "video_id": f"LONG{n}", "status": "excluded",
                  "exclusion_reason": "long_firearm"} for n in range(2)]
        with self.data.manifest.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        card = self.card("--manifest", str(self.data.manifest))
        self.assertIn("- Videos excluded at registration: long_firearm: 2", card)

    def test_excluded_frames_of_the_labels_are_listed_by_reason(self):
        labels = self.data.base / "labels" / "v1"
        write_json(labels / "meta.json", {
            "version": "v1", "profile": "mock_attack",
            "excluded": {"frames": 660, "by_reason": {"long_firearm": 660}}})
        card = self.card("--labels-dir", str(labels))
        self.assertIn("excluded frames long_firearm 660", card)


if __name__ == "__main__":
    unittest.main()
