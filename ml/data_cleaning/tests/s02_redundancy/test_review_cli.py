"""Review CLI tests: sample/report file I/O, overwrite guard and exit codes."""

from __future__ import annotations

import socket
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s02_redundancy.application.find_redundancy import OUTPUT_COLUMNS
from ml.data_cleaning.s02_redundancy.domain.review import REVIEW_COLUMNS
from ml.data_cleaning.s02_redundancy.review.cli import main

from .helpers import INDEX_COLUMNS, index_row, read_csv, write_csv
from .test_review import index_rows


class ReviewCliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.index = self.base / "redundancy_index.csv"
        self.review = self.base / "review" / "redundancy_review.csv"
        write_csv(self.index, OUTPUT_COLUMNS, index_rows())

    def run_main(self, *argv) -> int:
        self.stdout, self.stderr = StringIO(), StringIO()
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return main(list(argv))

    def sample(self, *extra) -> int:
        return self.run_main("sample", "--index", str(self.index), "--output", str(self.review),
                             *extra)

    def report(self) -> int:
        return self.run_main("report", "--review", str(self.review))

    def judge(self, values: list[str]) -> None:
        rows = read_csv(self.review)
        for row, value in zip(rows, values):
            row["judgment"] = value
        write_csv(self.review, REVIEW_COLUMNS, rows)

    def test_sample_writes_thirty_train_val_pairs(self):
        self.assertEqual(self.sample(), 0)
        rows = read_csv(self.review)
        self.assertEqual(len(rows), 30)
        self.assertEqual(list(rows[0]), REVIEW_COLUMNS)
        self.assertEqual({r["split"] for r in rows}, {"train", "val"})
        self.assertIn("30 pairs", self.stdout.getvalue())
        first = self.review.read_bytes()
        self.assertEqual(self.sample(), 0)
        self.assertEqual(self.review.read_bytes(), first)  # same seed, same sample

    def test_sample_splits_option(self):
        self.assertEqual(self.sample("--splits", "test", "--size", "5", "--seed", "1"), 0)
        self.assertEqual({r["split"] for r in read_csv(self.review)}, {"test"})
        self.assertEqual(self.sample("--splits", "train,holdout"), 2)

    def test_sample_refuses_to_replace_judged_work(self):
        self.assertEqual(self.sample(), 0)
        self.judge(["same"])
        before = self.review.read_bytes()
        self.assertEqual(self.sample("--seed", "3"), 2)
        self.assertEqual(self.review.read_bytes(), before)
        self.assertEqual(self.sample("--seed", "3", "--overwrite"), 0)
        self.assertNotEqual(self.review.read_bytes(), before)

    def test_sample_without_redundant_frames_or_index(self):
        write_csv(self.index, OUTPUT_COLUMNS, [])
        self.assertEqual(self.sample(), 1)
        self.index.unlink()
        self.assertEqual(self.sample(), 2)

    def test_report(self):
        self.assertEqual(self.sample(), 0)
        self.judge(["same", "different", "same", "same"])
        self.assertEqual(self.report(), 0)
        out = self.stdout.getvalue()
        self.assertIn("over-pruning rate: 25.0% (1 of 4 judged pairs different)", out)
        self.assertIn("26 unjudged", out)

    def test_report_errors(self):
        self.assertEqual(self.report(), 2)  # no review file yet
        self.assertEqual(self.sample(), 0)
        self.judge(["perhaps"])
        self.assertEqual(self.report(), 1)

    def test_serve_exits_two_on_busy_port_or_missing_review(self):
        self.assertEqual(self.run_main("serve", "--review", str(self.review), "--no-browser"), 2)
        self.assertEqual(self.sample(), 0)
        frames_index = self.base / "frames_index.csv"
        write_csv(frames_index, INDEX_COLUMNS, [index_row("a_000", "a")])
        with socket.socket() as busy:
            busy.bind(("127.0.0.1", 0))
            busy.listen()
            port = busy.getsockname()[1]
            self.assertEqual(self.run_main("serve", "--review", str(self.review),
                                           "--frames-index", str(frames_index),
                                           "--port", str(port), "--no-browser"), 2)


if __name__ == "__main__":
    unittest.main()
