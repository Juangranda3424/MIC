"""ONP provenance (S10): labels meta → s05r import → s05r export → s05a meta in the card."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s10_export.cli import main

from .helpers import Materialized, write_json

COCO_SHA = "a1b2c3d4e5f6" + "0" * 52
YOLOE_SHA = "0f1e2d3c4b5a" + "1" * 52
STAGES = ["s00_split", "s01_extract", "s02_redundancy", "s05a_preannotate", "s05r_review",
          "s05_import_labels", "s07_quality", "s08_materialize", "s10_export_card"]
BASE_STAGES = [s for s in STAGES if s not in ("s05a_preannotate", "s05r_review")]
NO_ONP = "WARNING: NO ONP REVIEW"


def _processing_rows(card: str) -> list[list[str]]:
    """The cells of each row of the card's Processing table."""
    section = card.split("## Processing\n", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("| ")][1:]
    return [[cell.strip() for cell in row.strip("|").split(" | ")] for row in rows]


class OnpProvenanceTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)
        self.data = Materialized(self.base)
        self.s05a = write_json(self.base / "preannotations/v1/meta.json", {
            "version": "v1", "created_at": "2026-11-01T00:00:00Z",
            "inputs": {"index": "/data/interim/frames_index.csv",
                       "frames_dir": "/data/interim/frames",
                       "redundancy": "/data/interim/redundancy_index.csv", "limit": None},
            "config": {"confidence": 0.25, "imgsz": 640, "device": None,
                       "detectors": {"coco": {"weights": "yolo26l.pt"},
                                     "yoloe": {"weights": "yoloe-26l-seg.pt"}}},
            "detectors": [
                {"detector": "coco", "weights": "yolo26l.pt", "weights_sha256": COCO_SHA,
                 "ultralytics": "8.4.189", "queries": ["cell phone", "bottle"],
                 "classes": [67, 39]},
                {"detector": "yoloe", "weights": "yoloe-26l-seg.pt",
                 "weights_sha256": YOLOE_SHA, "ultralytics": "8.4.189",
                 "queries": ["wallet", "keys"], "classes": None}],
            "counts": {"frames": 300, "proposals": 66}})
        self.export = write_json(self.base / "review/cvat/v1/meta.json", {
            "version": "v1", "created_at": "2026-11-02T00:00:00Z",
            "source": {"proposals": str(self.s05a.parent), "meta": str(self.s05a),
                       "version": "v1"},
            "frames_dir": "/data/interim/frames", "batch_size": 200,
            "counts": {"frames": 300, "batches": 2}})
        self.review = write_json(self.base / "review/onp/v1/meta.json", {
            "version": "v1", "created_at": "2026-11-03T00:00:00Z",
            "inputs": {"batches": str(self.export.parent), "batches_meta": str(self.export),
                       "cvat_exports": ["/tmp/task_1.zip"]},
            "imports": [{"batch_id": "batch_001", "cvat_export": "/tmp/task_1.zip"}],
            "counts": {"frames": 300, "reviewed_frames": 191, "pending_frames": 109,
                       "boxes": 39, "batches": {"batch_001": {"frames": 191, "boxes": 39}},
                       "pending_batches": ["batch_002"]}})
        self.labels = self.write_labels(str(self.review.parent))

    def write_labels(self, onp_review: str | None, **extra) -> Path:
        meta = {"version": "v1", "profile": "uclm",
                "labels": {"format": "coco", "frame_id_offset": 0},
                "inputs": {"kept_frames": 6, "onp_review": onp_review,
                           "onp_reviewed_frames": 191 if onp_review else 0},
                "boxes": {"total": 42, "by_source": ({"native": 3, "onp_review": 39}
                                                     if onp_review else {"native": 3})},
                **extra}
        return write_json(self.base / "labels/v1/meta.json", meta)

    def run_cli(self, *extra: str) -> tuple[int, str, str]:
        out, err = StringIO(), StringIO()
        argv = ["--dataset", str(self.data.dir), "--card-config", str(self.data.card),
                "--labels-dir", str(self.labels.parent), *extra]
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def card(self) -> str:
        return (self.data.dir / "DATASET_CARD.md").read_text(encoding="utf-8")

    def meta(self) -> dict:
        return json.loads((self.data.dir / "export_meta.json").read_text(encoding="utf-8"))

    def test_onp_rows_ordered_before_import_labels(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        self.assertIn("exported v1", out)
        self.assertNotIn(NO_ONP, err)
        rows = _processing_rows(self.card())
        self.assertEqual([row[0] for row in rows], STAGES)
        by_stage = {row[0]: row for row in rows}
        s05a_sha = hashlib.sha256(self.s05a.read_bytes()).hexdigest()
        self.assertEqual(by_stage["s05a_preannotate"][1], str(self.s05a.resolve()))
        self.assertEqual(by_stage["s05a_preannotate"][2], s05a_sha[:12])
        review_sha = hashlib.sha256(self.review.read_bytes()).hexdigest()
        self.assertEqual(by_stage["s05r_review"][1], str(self.review.resolve()))
        self.assertEqual(by_stage["s05r_review"][2], review_sha[:12])
        self.assertNotIn(NO_ONP, self.card())

    def test_parameter_text(self):
        self.assertEqual(self.run_cli()[0], 0)
        by_stage = {row[0]: row[3] for row in _processing_rows(self.card())}
        self.assertEqual(
            by_stage["s05a_preannotate"],
            "version v1, confidence 0.25, imgsz 640; coco: weights yolo26l.pt sha256 "
            "a1b2c3d4e5f6, ultralytics 8.4.189, prompts [cell phone, bottle], class filter "
            "[67, 39]; yoloe: weights yoloe-26l-seg.pt sha256 0f1e2d3c4b5a, ultralytics "
            "8.4.189, prompts [wallet, keys], class filter none")
        self.assertEqual(
            by_stage["s05r_review"],
            "export v1: batch size 200, batches 2; import v1: imported batches 1, "
            "reviewed frames 191, pending frames 109, boxes 39")
        self.assertEqual(
            by_stage["s05_import_labels"],
            "version v1, profile uclm, format coco, frame_id_offset 0, onp reviewed frames "
            "191, boxes by source native 3, onp_review 39")

    def test_export_meta_configs_include_onp_stages(self):
        self.assertEqual(self.run_cli()[0], 0)
        configs = self.meta()["configs"]
        self.assertEqual(list(configs), STAGES)
        self.assertEqual(configs["s05a_preannotate"],
                         {"path": str(self.s05a.resolve()),
                          "sha256": hashlib.sha256(self.s05a.read_bytes()).hexdigest()})
        self.assertEqual(configs["s05r_review"],
                         {"path": str(self.review.resolve()),
                          "sha256": hashlib.sha256(self.review.read_bytes()).hexdigest()})

    def test_reproduce_lists_onp_commands(self):
        self.assertEqual(self.run_cli()[0], 0)
        card = self.card()
        reproduce = card.split("## How to reproduce", 1)[1].split("```sh\n", 1)[1]
        lines = reproduce.split("```", 1)[0].splitlines()
        s05a = (f"python -m ml.data_cleaning.s05a_preannotate --index "
                f"/data/interim/frames_index.csv --frames-dir /data/interim/frames "
                f"--redundancy /data/interim/redundancy_index.csv "
                f"--output-dir {self.s05a.parent.parent.resolve()} --version v1")
        export = (f"python -m ml.data_cleaning.s05r_review export --proposals "
                  f"{self.s05a.parent.resolve()} --frames-dir /data/interim/frames "
                  f"--output-dir {self.export.parent.parent.resolve()} --batch-size 200 "
                  f"--version v1")
        imp = (f"python -m ml.data_cleaning.s05r_review import --batches "
               f"{self.export.parent.resolve()} --cvat-export <CVAT export zip of each "
               f"reviewed batch> --output-dir {self.review.parent.parent.resolve()} "
               f"--version v1")
        self.assertEqual(lines[4:7], [s05a, export, imp])
        self.assertTrue(lines[7].startswith("python -m ml.data_cleaning.s05_import_labels "))
        self.assertTrue(lines[7].endswith(f" --reviewed-onp {self.review.parent.resolve()}"))

    def test_relative_onp_review_resolves_against_cwd(self):
        self.labels = self.write_labels("review/onp/v1")
        cwd = os.getcwd()
        os.chdir(self.base)
        self.addCleanup(os.chdir, cwd)
        code, _, err = self.run_cli()
        self.assertEqual(code, 0, err)
        self.assertEqual(self.meta()["configs"]["s05r_review"]["path"],
                         str(self.review.resolve()))

    def test_null_onp_review_warns_and_has_no_onp_rows(self):
        self.labels = self.write_labels(None)
        code, _, err = self.run_cli()
        self.assertEqual(code, 0, err)
        self.assertIn(f"{NO_ONP}: labels v1 have no reviewed ONP labels", err)
        card = self.card()
        self.assertIn(f"> **{NO_ONP}.** The labels (`s05_import_labels` v1) have no "
                      "reviewed non-dangerous object (ONP) labels", card)
        self.assertEqual([row[0] for row in _processing_rows(card)], BASE_STAGES)
        self.assertEqual(list(self.meta()["configs"]), BASE_STAGES)
        self.assertNotIn("s05a_preannotate", card)
        self.assertNotIn("--reviewed-onp", card)
        self.assertIn("| s05_import_labels |", card)
        self.assertIn("frame_id_offset 0, boxes by source native 3 |", card)

    def assert_broken(self, *fragments: str) -> None:
        before = self.data.files()
        for extra in ((), ("--check-only",)):
            code, out, err = self.run_cli(*extra)
            self.assertEqual(code, 2, err)
            self.assertEqual(out, "")
            self.assertIn("ERROR: ONP provenance:", err)
            for fragment in fragments:
                self.assertIn(fragment, err)
            self.assertEqual(self.data.files(), before)

    def test_missing_review_meta_exits_2(self):
        self.review.unlink()
        self.assert_broken(str(self.review), "labels meta.json inputs.onp_review")

    def test_missing_export_meta_exits_2(self):
        self.export.unlink()
        self.assert_broken(str(self.export), "inputs.batches_meta")

    def test_missing_preannotate_meta_exits_2(self):
        self.s05a.unlink()
        self.assert_broken(str(self.s05a), "source.meta")

    def test_unreadable_meta_exits_2(self):
        self.export.write_text("{not json", encoding="utf-8")
        self.assert_broken(str(self.export), "cannot read")

    def test_missing_link_key_exits_2(self):
        write_json(self.export, {"version": "v1", "batch_size": 200, "source": {}})
        self.assert_broken(str(self.export), "no source.meta")


class PreviousBehaviorTest(unittest.TestCase):
    """Exports whose labels meta predates the ONP review keep their processing rows."""

    def test_labels_meta_without_inputs_keeps_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Materialized(Path(tmp))
            labels = write_json(Path(tmp) / "labels/v1/meta.json",
                                {"version": "v1", "profile": "uclm",
                                 "labels": {"format": "coco", "frame_id_offset": 0}})
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = main(["--dataset", str(data.dir), "--card-config", str(data.card),
                             "--labels-dir", str(labels.parent)])
            self.assertEqual(code, 0, err.getvalue())
            card = (data.dir / "DATASET_CARD.md").read_text(encoding="utf-8")
            rows = _processing_rows(card)
            self.assertEqual([row[0] for row in rows], BASE_STAGES)
            self.assertIn(["s05_import_labels", str(labels.resolve()),
                           hashlib.sha256(labels.read_bytes()).hexdigest()[:12],
                           "version v1, profile uclm, format coco, frame_id_offset 0"], rows)
            self.assertNotIn("--reviewed-onp", card)
            self.assertNotIn("s05a_preannotate", card)
            # Labels written before the ONP review have none either: the card says so.
            self.assertIn(NO_ONP, err.getvalue())
            self.assertIn(NO_ONP, card)

    def test_no_labels_dir_has_no_onp_rows_nor_warning(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Materialized(Path(tmp))
            out, err = StringIO(), StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                code = main(["--dataset", str(data.dir), "--card-config", str(data.card)])
            self.assertEqual(code, 0, err.getvalue())
            self.assertNotIn(NO_ONP, err.getvalue())
            card = (data.dir / "DATASET_CARD.md").read_text(encoding="utf-8")
            self.assertNotIn(NO_ONP, card)
            self.assertEqual([row[0] for row in _processing_rows(card)], BASE_STAGES)


if __name__ == "__main__":
    unittest.main()
