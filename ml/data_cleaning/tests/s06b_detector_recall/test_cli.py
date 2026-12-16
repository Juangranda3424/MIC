"""CLI tests: outputs, exact summary, flags, exit codes and version safety."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s06b_detector_recall.cli import main, parse_args
from ml.data_cleaning.s06b_detector_recall.domain.recall import RECALL_COLUMNS

from .helpers import (
    PROPOSAL_COLUMNS, frame, proposal, read_csv, reviewed_box, status, write_proposals,
    write_reviewed,
)

BOX, FAR = (100, 100, 50, 50), (400, 300, 50, 50)

EXPECTED_STDOUT = """\
billetera: insufficient_sample (0 of 2 frames, 0 instances, 0 detected, recall n/a)
llaves: ok (2 of 2 frames, 2 instances, 2 detected, recall 1.0000)
linterna: insufficient_sample (0 of 2 frames, 0 instances, 0 detected, recall n/a)
tarjeta: insufficient_sample (0 of 2 frames, 0 instances, 0 detected, recall n/a)
taladro: insufficient_sample (0 of 2 frames, 0 instances, 0 detected, recall n/a)
escoba: sam3_fallback (2 of 2 frames, 3 instances, 1 detected, recall 0.3333)
baston: insufficient_sample (1 of 2 frames, 1 instances, 0 detected, recall 0.0000)
tripode: ok (2 of 2 frames, 2 instances, 1 detected, recall 0.5000)
billete: insufficient_sample (0 of 2 frames, 0 instances, 0 detected, recall n/a)
sam3 objects: ["escoba"]
"""


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "recall"
        frames = [frame("f1"), frame("f2"), frame("f3", status="unreadable", size=("", ""))]
        proposals = [proposal("f1", "llaves", BOX), proposal("f2", "llaves", FAR),
                     proposal("f1", "escoba", BOX), proposal("f2", "escoba", BOX, detector="coco"),
                     proposal("f1", "tripode", FAR)]
        boxes = [reviewed_box("f1", "llaves", BOX), reviewed_box("f2", "llaves", FAR),
                 reviewed_box("f1", "escoba", BOX), reviewed_box("f1", "escoba", FAR),
                 reviewed_box("f2", "escoba", BOX), reviewed_box("f3", "escoba", BOX),
                 reviewed_box("f1", "tripode", FAR), reviewed_box("f2", "tripode", BOX),
                 reviewed_box("f2", "baston", BOX)]
        self.proposals = write_proposals(self.base / "pre_v1", proposals, frames)
        self.reviewed = write_reviewed(self.base / "rev_v1", boxes,
                                       [status("f1", n_boxes=4), status("f3"),
                                        status("f2", n_boxes=4)])

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def argv(self, *extra: str, proposals: Path | None = None) -> list[str]:
        return ["--proposals", str(proposals or self.proposals), "--reviewed", str(self.reviewed),
                "--sample-size", "2", "--output-dir", str(self.out), *extra]

    def test_writes_recall_and_meta_and_prints_exact_summary(self):
        code, out, err = self.run_cli(*self.argv())
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(out, EXPECTED_STDOUT)
        columns, rows = read_csv(self.out / "v1" / "recall.csv")
        self.assertEqual(columns, RECALL_COLUMNS)
        escoba = next(r for r in rows if r["object"] == "escoba")
        self.assertEqual(escoba, {"object": "escoba", "query": "broom", "detector": "yoloe",
                                  "sample_frames": "2", "instances": "3", "detected": "1",
                                  "recall": "0.3333", "threshold": "0.5",
                                  "decision": "sam3_fallback"})
        self.assertEqual(next(r for r in rows if r["object"] == "billetera")["recall"], "")
        meta = json.loads((self.out / "v1" / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["stage"], "s06b_detector_recall")
        self.assertEqual(meta["version"], "v1")
        self.assertEqual(meta["inputs"]["proposals"], str(self.proposals.resolve()))
        self.assertEqual(meta["inputs"]["reviewed"], str(self.reviewed.resolve()))
        self.assertEqual(meta["parameters"], {"detector": "yoloe", "sample_size": 2,
                                              "threshold": 0.5, "iou": 0.5})
        self.assertEqual(meta["sam3_objects"], ["escoba"])
        self.assertEqual(meta["counts"]["by_decision"],
                         {"ok": 2, "sam3_fallback": 1, "insufficient_sample": 6})
        self.assertEqual(meta["samples"]["escoba"], ["f1", "f2"])
        self.assertIn("created_at", meta)
        self.assertEqual(sorted(p.name for p in (self.out / "v1").iterdir()),
                         ["meta.json", "recall.csv"])

    def test_no_fallback_prints_none(self):
        code, out, _ = self.run_cli(*self.argv("--threshold", "0.3"))
        self.assertEqual(code, 0)
        self.assertTrue(out.endswith("sam3 objects: none\n"))
        self.assertIn("escoba: ok (2 of 2 frames, 3 instances, 1 detected, recall 0.3333)", out)

    def test_coco_detector_measures_coco_objects(self):
        code, out, _ = self.run_cli(*self.argv("--detector", "coco"))
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[0],
                         "celular: insufficient_sample (0 of 2 frames, 0 instances, 0 detected, recall n/a)")
        self.assertEqual(len(out.splitlines()), 6)

    def test_defaults(self):
        args = parse_args(["--proposals", "p", "--reviewed", "r"])
        self.assertEqual((args.detector, args.sample_size, args.threshold, args.iou,
                          args.version, args.overwrite),
                         ("yoloe", 50, 0.5, 0.5, "v1", False))
        self.assertTrue(str(args.output_dir).endswith("ml/datasets/preannotations/recall"))

    def test_help_documents_the_flags(self):
        with self.assertRaises(SystemExit), redirect_stdout(StringIO()) as out:
            parse_args(["--help"])
        for flag in ("--proposals", "--reviewed", "--detector", "--sample-size", "--threshold",
                     "--iou", "--output-dir", "--version", "--overwrite"):
            self.assertIn(flag, out.getvalue())

    def test_existing_version_refused_without_overwrite_and_left_unchanged(self):
        self.assertEqual(self.run_cli(*self.argv())[0], 0)
        recall = self.out / "v1" / "recall.csv"
        before = recall.read_bytes()
        code, out, err = self.run_cli(*self.argv("--threshold", "0.3"))
        self.assertEqual((code, out), (2, ""))
        self.assertIn("already exists; pass --overwrite", err)
        self.assertEqual(recall.read_bytes(), before)
        code, _, _ = self.run_cli(*self.argv("--threshold", "0.3", "--overwrite"))
        self.assertEqual(code, 0)
        self.assertNotEqual(recall.read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["v1"])

    def test_invalid_parameters_exit_2_without_outputs(self):
        for extra, message in [(("--threshold", "0"), "threshold must be > 0 and <= 1"),
                               (("--threshold", "1.5"), "threshold must be > 0 and <= 1"),
                               (("--sample-size", "0"), "sample size must be an integer >= 1"),
                               (("--iou", "2"), "iou must be > 0 and <= 1"),
                               (("--detector", "sam3"), "unknown detector 'sam3'"),
                               (("--version", "../x"), "invalid version '../x'")]:
            with self.subTest(extra=extra):
                code, out, err = self.run_cli(*self.argv(*extra))
                self.assertEqual((code, out), (2, ""))
                self.assertIn(f"ERROR: {message}", err)
                self.assertFalse(self.out.exists())

    def test_non_numeric_threshold_is_an_argparse_error(self):
        with self.assertRaises(SystemExit) as ctx, redirect_stderr(StringIO()):
            main(self.argv("--threshold", "half"))
        self.assertEqual(ctx.exception.code, 2)
        self.assertFalse(self.out.exists())

    def test_missing_file_column_or_size_mismatch_exit_2_without_outputs(self):
        code, _, err = self.run_cli(*self.argv(proposals=self.base / "nope"))
        self.assertEqual(code, 2)
        self.assertIn("ERROR:", err)
        legacy = write_proposals(self.base / "legacy", [], [frame("f1")],
                                 proposal_columns=[c for c in PROPOSAL_COLUMNS if c != "detector"])
        code, _, err = self.run_cli(*self.argv(proposals=legacy))
        self.assertEqual(code, 2)
        self.assertIn("proposals is missing columns: detector", err)
        resized = write_proposals(self.base / "resized", [], [frame("f1", size=(1280, 960)),
                                                              frame("f2")])
        code, _, err = self.run_cli(*self.argv(proposals=resized))
        self.assertEqual(code, 2)
        self.assertIn("frame f1: reviewed box size 640x480 differs from the pre-annotation "
                      "frame size 1280x960", err)
        self.assertFalse(self.out.exists())

    def test_output_inside_an_input_is_refused(self):
        code, _, err = self.run_cli("--proposals", str(self.proposals), "--reviewed",
                                    str(self.reviewed), "--output-dir", str(self.reviewed / "r"))
        self.assertEqual(code, 2)
        self.assertIn("is inside the reviewed dir", err)
        self.assertFalse((self.reviewed / "r").exists())


if __name__ == "__main__":
    unittest.main()
