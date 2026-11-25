"""CLI tests: --take-objects (declared object per own ONP take -> manifest ``onp_object``)."""

from __future__ import annotations

import csv
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.common.profile import load_profile
from ml.data_cleaning.s00_register.adapters.csv_manifest import write_manifest
from ml.data_cleaning.s00_register.application.build_manifest import build_manifest
from ml.data_cleaning.s00_register.cli import main
from ml.data_cleaning.s00_register.domain.video_record import COLUMNS

from .helpers import fake_probe

SHOT_LIST = Path(__file__).resolve().parents[2] / "recording_plan" / "shot_list.csv"
SIDECAR_COLUMNS = ["take_id", "class_code", "object", "object_used"]


class TakeObjectsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "in"
        self.root.mkdir()
        for name, data in (("AF_C01_P001_V01_T001", b"af1"), ("AF_C02_P001_V01_T001", b"af2"),
                           ("ONP_C01_P001_V01_T007", b"onp1"), ("ONP_C02_P001_V01_T007", b"onp2"),
                           ("ONP_C01_P001_V01_T008", b"onp3")):
            (self.root / f"{name}.mp4").write_bytes(data)
        self.out = self.base / "out" / "manifest.csv"

    def sidecar(self, rows: list[dict], columns: list[str] = SIDECAR_COLUMNS) -> Path:
        path = self.base / "shot_list.csv"
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def valid_rows(self, **overrides: str) -> list[dict]:
        used = {"T001": "", "T007": "celular", "T008": "billetera", **overrides}
        return [{"take_id": take, "class_code": "AF" if take == "T001" else "ONP",
                 "object": "replica_handgun" if take == "T001" else used[take],
                 "object_used": value} for take, value in used.items()]

    def run_cli(self, *extra: str) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(["--input", str(self.root), "--output", str(self.out),
                         "--profile", "own_recordings", *extra], probe=fake_probe)
        return code, out.getvalue(), err.getvalue()

    def read_manifest(self) -> tuple[list[str], list[dict]]:
        with self.out.open(newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            return list(reader.fieldnames or []), rows

    def assert_rejected(self, sidecar: Path, message: str) -> None:
        code, out, err = self.run_cli("--take-objects", str(sidecar))
        self.assertEqual(code, 2)
        self.assertIn(f"ERROR: {message}", err)
        self.assertNotIn("manifest written", out)
        self.assertFalse(self.out.exists())

    def test_without_take_objects_the_manifest_is_unchanged(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        expected = self.base / "expected.csv"
        rows, _ = build_manifest(self.root, "own", load_profile("own_recordings").name_regex,
                                 probe=fake_probe, profile=load_profile("own_recordings"))
        write_manifest(rows, expected)
        self.assertEqual(self.out.read_bytes(), expected.read_bytes())
        self.assertEqual(self.read_manifest()[0], COLUMNS)
        self.assertNotIn("onp_object", out)

    def test_declared_objects_fill_the_onp_object_column(self):
        code, out, err = self.run_cli("--take-objects", str(self.sidecar(self.valid_rows())))
        self.assertEqual(code, 0, err)
        self.assertEqual(err, "")
        columns, rows = self.read_manifest()
        self.assertEqual(columns, COLUMNS + ["onp_object"])
        self.assertEqual({r["video_id"]: r["onp_object"] for r in rows},
                         {"AF_C01_P001_V01_T001": "", "AF_C02_P001_V01_T001": "",
                          "ONP_C01_P001_V01_T007": "celular", "ONP_C02_P001_V01_T007": "celular",
                          "ONP_C01_P001_V01_T008": "billetera"})
        self.assertIn("by onp_object: {'billetera': 1, 'celular': 2}", out)

    def test_takes_not_recorded_are_ignored(self):
        rows = self.valid_rows() + [{"take_id": "T099", "class_code": "ONP", "object": "escoba",
                                     "object_used": ""}]
        code, _, err = self.run_cli("--take-objects", str(self.sidecar(rows)))
        self.assertEqual(code, 0, err)

    def test_the_shipped_shot_list_is_a_valid_sidecar(self):
        for path in self.root.glob("ONP_*"):
            path.unlink()
        code, out, err = self.run_cli("--take-objects", str(SHOT_LIST))
        self.assertEqual(code, 0, err)
        self.assertIn("by onp_object: {}", out)
        self.assertEqual(self.read_manifest()[0], COLUMNS + ["onp_object"])

    def test_unknown_object_key_exits_2(self):
        sidecar = self.sidecar(self.valid_rows(T007="pistola"))
        self.assert_rejected(sidecar, f"{sidecar}: take T007: object_used 'pistola' is not an "
                                      "object of the list (common/onp_objects.py)")

    def test_object_on_a_non_onp_take_exits_2(self):
        self.assert_rejected(
            self.sidecar(self.valid_rows(T001="celular")),
            "video AF_C01_P001_V01_T001: take T001 declares object 'celular' but its "
            "category is arma_de_fuego, not objeto_no_peligroso")

    def test_onp_take_without_object_exits_2(self):
        sidecar = self.sidecar(self.valid_rows(T008=""))
        self.assert_rejected(sidecar, f"video ONP_C01_P001_V01_T008: ONP take T008 has no "
                                      f"object_used in {sidecar}")
        sidecar = self.sidecar([r for r in self.valid_rows() if r["take_id"] != "T008"])
        self.assert_rejected(sidecar, f"video ONP_C01_P001_V01_T008: ONP take T008 has no "
                                      f"object_used in {sidecar}")

    def test_every_error_is_reported(self):
        code, _, err = self.run_cli("--take-objects",
                                    str(self.sidecar(self.valid_rows(T001="celular", T008=""))))
        self.assertEqual(code, 2)
        self.assertEqual(err.count("ERROR: "), 3)  # T001 on both cameras, T008

    def test_duplicated_take_exits_2(self):
        sidecar = self.sidecar(self.valid_rows() + self.valid_rows()[1:2])
        self.assert_rejected(sidecar, f"{sidecar}: take T007 is listed more than once")

    def test_missing_column_or_file_exits_2(self):
        sidecar = self.sidecar([{"take_id": "T007"}], columns=["take_id"])
        self.assert_rejected(sidecar, "take objects is missing columns: object_used")
        code, _, err = self.run_cli("--take-objects", str(self.base / "nope.csv"))
        self.assertEqual(code, 2)
        self.assertIn("ERROR:", err)
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
