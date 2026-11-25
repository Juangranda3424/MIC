"""CLI tests: --manifest cross-check of the declared object of own ONP takes."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s06_onp_inventory.cli import main

from .helpers import box_row, frame_row, read_csv, write_csv, write_labels

MANIFEST_COLUMNS = ["video_id", "category", "take_id", "status", "onp_object"]
TAKE_CHECK_COLUMNS = ["dataset", "video_id", "take_id", "object", "reviewed_frames",
                      "instances"]


def manifest_row(video_id: str, take_id: str, onp_object: str = "",
                 category: str = "objeto_no_peligroso", status: str = "pending_label") -> dict:
    return {"video_id": video_id, "category": category, "take_id": take_id, "status": status,
            "onp_object": onp_object}


class TakeCheckTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "inventory"
        self.uclm = write_labels(self.base / "uclm_v1", [frame_row("u1_f0", "u1")],
                                 [box_row("u1_f0", "celular", "u1")])
        self.own = write_labels(
            self.base / "own_v1",
            [frame_row("w1_f0", "w1"), frame_row("w2_f0", "w2"), frame_row("w2_f1", "w2"),
             frame_row("w3_f0", "w3", label_state="unlabeled", box_count=0),
             frame_row("w4_f0", "w4", category="arma_de_fuego")],
            [box_row("w1_f0", "celular", "w1"), box_row("w2_f0", "celular", "w2"),
             box_row("w4_f0", "", "w4", box_source="native", class_name="arma_de_fuego")])
        self.manifest = self.write_manifest([
            manifest_row("w1", "T007", "celular"),
            manifest_row("w2", "T008", "billetera"),
            manifest_row("w3", "T009", "llaves"),
            manifest_row("w4", "T001", category="arma_de_fuego"),
            manifest_row("w5", "T010", "botella", status="excluded"),
        ])

    def write_manifest(self, rows: list[dict], columns: list[str] = MANIFEST_COLUMNS) -> Path:
        path = self.base / "manifest.csv"
        write_csv(path, columns, rows)
        return path

    def run_cli(self, *argv: str) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def argv(self, *extra: str) -> list[str]:
        return ["--labels", f"uclm={self.uclm}", "--labels", f"own={self.own}",
                "--output-dir", str(self.out), *extra]

    def test_lists_onp_takes_without_their_object(self):
        code, out, err = self.run_cli(*self.argv("--manifest", f"own={self.manifest}"))
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        columns, rows = read_csv(self.out / "take_check.csv")
        self.assertEqual(columns, TAKE_CHECK_COLUMNS)
        self.assertEqual([tuple(r.values()) for r in rows],
                         [("own", "w2", "T008", "billetera", "2", "0"),
                          ("own", "w3", "T009", "llaves", "0", "0")])
        self.assertIn("onp takes checked: 3\n", out)
        self.assertIn("onp takes without their object: 2\n", out)
        self.assertIn("own w2 take T008 (billetera): 0 instances in 2 reviewed frames\n", out)
        self.assertIn("own w3 take T009 (llaves): 0 instances in 0 reviewed frames\n", out)
        self.assertIn(f"take check written to {self.out / 'take_check.csv'}\n", out)
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["take_check"], {"manifests": {"own": str(self.manifest)},
                                              "checked": 3, "without_object": 2})

    def test_without_manifest_the_stage_is_unchanged(self):
        code, out, err = self.run_cli(*self.argv("--min-train", "1", "--min-val", "0",
                                                 "--min-test", "0"))
        self.assertEqual(code, 0, err)
        self.assertEqual(sorted(p.name for p in self.out.iterdir()),
                         ["gaps.csv", "inventory.csv", "meta.json"])
        meta = json.loads((self.out / "meta.json").read_text(encoding="utf-8"))
        self.assertNotIn("take_check", meta)
        lines = out.splitlines()
        self.assertEqual(lines[:3], ["datasets: uclm, own", "onp instances: train 3, val 0, test 0",
                                     "cells below minimum: 12 of 39"])
        self.assertEqual(len(lines), 3 + 12 + 3)
        self.assertTrue(lines[-1].startswith(f"meta written to {self.out / 'meta.json'} ("))

    def test_manifest_for_an_unknown_dataset_exits_2(self):
        code, _, err = self.run_cli(*self.argv("--manifest", f"mock={self.manifest}"))
        self.assertEqual(code, 2)
        self.assertIn("ERROR: --manifest names dataset 'mock', not given with --labels", err)
        self.assertFalse(self.out.exists())

    def test_malformed_or_repeated_manifest_exits_2(self):
        code, _, err = self.run_cli(*self.argv("--manifest", str(self.manifest)))
        self.assertEqual(code, 2)
        self.assertIn(f"ERROR: --manifest expects <name>=<file>, got '{self.manifest}'", err)
        code, _, err = self.run_cli(*self.argv("--manifest", f"own={self.manifest}",
                                               "--manifest", f"own={self.manifest}"))
        self.assertEqual(code, 2)
        self.assertIn("ERROR: --manifest names dataset 'own' more than once", err)
        self.assertFalse(self.out.exists())

    def test_manifest_without_onp_object_exits_2(self):
        row = {k: v for k, v in manifest_row("w1", "T007").items() if k != "onp_object"}
        manifest = self.write_manifest([row], MANIFEST_COLUMNS[:-1])
        code, _, err = self.run_cli(*self.argv("--manifest", f"own={manifest}"))
        self.assertEqual(code, 2)
        self.assertIn("ERROR: own manifest is missing columns: onp_object", err)
        self.assertFalse(self.out.exists())

    def test_unknown_object_in_manifest_exits_2(self):
        manifest = self.write_manifest([manifest_row("w1", "T007", "pistola")])
        code, _, err = self.run_cli(*self.argv("--manifest", f"own={manifest}"))
        self.assertEqual(code, 2)
        self.assertIn("ERROR: own manifest video w1: onp_object 'pistola' is not an object of "
                      "the list (common/onp_objects.py)", err)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
