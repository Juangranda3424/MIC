"""Tests for the shared CSV helpers and split-list parsing in ``common``."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.common.csv_io import read_rows, read_table, write_rows_atomic
from ml.data_cleaning.common.splits import parse_splits


class CsvIoTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.path = Path(self._tmp.name) / "sub" / "table.csv"

    def test_atomic_write_round_trip_without_leftovers(self):
        write_rows_atomic([{"a": "1", "b": "x"}], self.path, ["a", "b"])
        self.assertEqual(self.path.read_text(), "a,b\n1,x\n")
        self.assertEqual(read_table(self.path), (["a", "b"], [{"a": "1", "b": "x"}]))
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["table.csv"])
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o644)

    def test_atomic_write_keeps_the_previous_mode(self):
        write_rows_atomic([], self.path, ["a"])
        os.chmod(self.path, 0o600)
        write_rows_atomic([{"a": "2"}], self.path, ["a"])
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_failed_write_leaves_the_old_file(self):
        write_rows_atomic([{"a": "1"}], self.path, ["a"])
        with self.assertRaises(ValueError):
            write_rows_atomic([{"zzz": "1"}], self.path, ["a"])  # unknown key
        self.assertEqual(self.path.read_text(), "a\n1\n")
        self.assertEqual([p.name for p in self.path.parent.iterdir()], ["table.csv"])

    def test_read_rows_requires_columns(self):
        write_rows_atomic([{"a": "1"}], self.path, ["a"])
        self.assertEqual(read_rows(self.path, ["a"], "table"), [{"a": "1"}])
        with self.assertRaisesRegex(ValueError, "table is missing columns: b"):
            read_rows(self.path, ["a", "b"], "table")


class ParseSplitsTest(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse_splits(" Train,val,train "), ("train", "val"))
        self.assertEqual(parse_splits("test"), ("test",))

    def test_rejects_empty_or_unknown(self):
        for text in ("", " , ", "train,holdout"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_splits(text)


if __name__ == "__main__":
    unittest.main()
