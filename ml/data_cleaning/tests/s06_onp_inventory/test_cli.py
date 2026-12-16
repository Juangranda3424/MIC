"""CLI tests: outputs, summary, flags and exit codes."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s06_onp_inventory.cli import main, parse_args
from ml.data_cleaning.s06_onp_inventory.domain.inventory import GAP_COLUMNS, INVENTORY_COLUMNS

from .helpers import BOX_COLUMNS, box_row, frame_row, read_csv, write_labels


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "inventory"
        self.uclm = write_labels(
            self.base / "uclm_v1",
            [frame_row("v1_f0", "v1", "train"), frame_row("v2_f0", "v2", "val")],
            [box_row("v1_f0", "celular"), box_row("v2_f0", "llaves", "v2", "val")],
            meta={"version": "v1", "profile": "uclm"})
        self.own = write_labels(
            self.base / "own_v1",
            [frame_row("w1_f0", "w1", "test")],
            [box_row("w1_f0", "celular", "w1", "test")],
            meta={"version": "v1"})

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def default_argv(self, *extra: str) -> list[str]:
        return ["--labels", f"uclm={self.uclm}", "--labels", f"own={self.own}",
                "--output-dir", str(self.out), *extra]

    def test_writes_inventory_gaps_and_meta(self):
        code, out, err = self.run_cli(*self.default_argv("--min-train", "2", "--min-val", "1",
                                                         "--min-test", "1"))
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        columns, rows = read_csv(self.out / "inventory.csv")
        self.assertEqual(columns, INVENTORY_COLUMNS)
        self.assertEqual(len(rows), 14 * 3 * 2)
        celular = next(r for r in rows if (r["object"], r["split"], r["dataset"])
                       == ("celular", "train", "uclm"))
        self.assertEqual((celular["instances"], celular["frames"], celular["videos"]),
                         ("1", "1", "1"))
        columns, gaps = read_csv(self.out / "gaps.csv")
        self.assertEqual(columns, GAP_COLUMNS)
        celular_gap = next(g for g in gaps if (g["object"], g["split"]) == ("celular", "train"))
        self.assertEqual((celular_gap["instances"], celular_gap["minimum"],
                          celular_gap["missing"], celular_gap["datasets"]),
                         ("1", "2", "1", "uclm=1;own=0"))
        self.assertFalse(any((g["object"], g["split"]) == ("llaves", "val") for g in gaps))
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["stage"], "s06_onp_inventory")
        self.assertEqual(meta["minimums"], {"train": 2, "val": 1, "test": 1})
        self.assertEqual(meta["inputs"]["uclm"]["labels_dir"], str(self.uclm))
        self.assertEqual(meta["inputs"]["uclm"]["version"], "v1")
        self.assertEqual(meta["totals"]["onp_instances"], {"train": 1, "val": 1, "test": 1})
        self.assertEqual(meta["totals"]["cells_below_minimum"], len(gaps))
        self.assertIn("runtime_s", meta)
        self.assertIn("onp instances: train 1, val 1, test 1", out)
        self.assertIn(f"cells below minimum: {len(gaps)} of 42", out)
        self.assertIn("celular train: 1 of 2 (missing 1)", out)
        self.assertIn(f"inventory written to {self.out / 'inventory.csv'}", out)
        self.assertIn(f"gaps written to {self.out / 'gaps.csv'}", out)

    def test_default_minimums_are_30_10_10(self):
        args = parse_args(self.default_argv())
        self.assertEqual((args.min_train, args.min_val, args.min_test), (30, 10, 10))
        code, out, _ = self.run_cli(*self.default_argv())
        self.assertEqual(code, 0)
        self.assertIn("celular train: 1 of 30 (missing 29)", out)

    def test_help_documents_the_flags(self):
        with self.assertRaises(SystemExit), redirect_stdout(StringIO()) as out:
            parse_args(["--help"])
        text = out.getvalue()
        for flag in ("--labels", "--min-train", "--min-val", "--min-test", "--output-dir"):
            self.assertIn(flag, text)

    def test_labels_without_name_uses_the_folder_name(self):
        code, _, err = self.run_cli("--labels", str(self.uclm), "--output-dir", str(self.out))
        self.assertEqual(code, 0, err)
        _, rows = read_csv(self.out / "inventory.csv")
        self.assertEqual({r["dataset"] for r in rows}, {"uclm_v1"})

    def test_malformed_labels_and_negative_minimum_exit_2(self):
        code, _, err = self.run_cli("--labels", f"={self.uclm}", "--output-dir", str(self.out))
        self.assertEqual(code, 2)
        self.assertIn("ERROR: --labels", err)
        code, _, err = self.run_cli(*self.default_argv("--min-val", "-1"))
        self.assertEqual(code, 2)
        self.assertIn("ERROR: minimum for val", err)
        self.assertFalse(self.out.exists())

    def test_missing_file_and_missing_column_exit_2_without_outputs(self):
        code, _, err = self.run_cli("--labels", f"x={self.base / 'nope'}",
                                    "--output-dir", str(self.out))
        self.assertEqual(code, 2)
        self.assertIn("ERROR:", err)
        legacy = write_labels(self.base / "legacy", [frame_row("v1_f0")],
                              [{k: v for k, v in box_row("v1_f0", "celular").items()
                                if k not in ("box_source", "original_class")}],
                              box_columns=BOX_COLUMNS[:-2])
        code, _, err = self.run_cli("--labels", f"legacy={legacy}", "--output-dir", str(self.out))
        self.assertEqual(code, 2)
        self.assertIn("legacy boxes is missing columns: box_source, original_class", err)
        self.assertFalse(self.out.exists())

    def test_unknown_object_key_exit_2(self):
        bad = write_labels(self.base / "bad", [frame_row("v1_f0")], [box_row("v1_f0", "pistola")])
        code, _, err = self.run_cli("--labels", f"bad={bad}", "--output-dir", str(self.out))
        self.assertEqual(code, 2)
        self.assertIn("original_class 'pistola'", err)


if __name__ == "__main__":
    unittest.main()
