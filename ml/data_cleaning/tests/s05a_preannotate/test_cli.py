"""CLI tests: output files, version guard, exit codes and the missing-ultralytics message."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest import mock

from ml.data_cleaning.s05a_preannotate.adapters.ultralytics_detectors import build_detectors
from ml.data_cleaning.s05a_preannotate.application.preannotate import (
    FRAME_COLUMNS, PROPOSAL_COLUMNS,
)
from ml.data_cleaning.s05a_preannotate.cli import main
from ml.data_cleaning.s05a_preannotate.domain.config import PreannotateConfig
from ml.data_cleaning.s05a_preannotate.domain.errors import PreannotateError
from ml.data_cleaning.s05a_preannotate.domain.proposals import Detection

from .helpers import INDEX_COLUMNS, FakeDetector, index_row, read_csv, touch_frames, write_csv


class CliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        self.frames = base / "frames"
        self.index = base / "frames_index.csv"
        self.out = base / "preannotations"
        rows = [index_row("A", 0), index_row("A", 12)]
        write_csv(self.index, INDEX_COLUMNS, rows)
        touch_frames(self.frames, rows)
        self.detectors = [FakeDetector("coco", {"A_f00000.jpg": [
            Detection("cell phone", 0.9, 10, 10, 30, 50)]}), FakeDetector("yoloe")]

    def run_cli(self, *extra: str, factory=None) -> tuple[int, str, str]:
        argv = ["--index", str(self.index), "--frames-dir", str(self.frames),
                "--output-dir", str(self.out), *extra]
        out, err = StringIO(), StringIO()
        factory = factory or (lambda config: self.detectors)
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv, detector_factory=factory)
        return code, out.getvalue(), err.getvalue()

    def test_writes_versioned_outputs(self):
        code, out, err = self.run_cli()
        self.assertEqual(code, 0, err)
        version = self.out / "v1"
        columns, proposals = read_csv(version / "proposals.csv")
        self.assertEqual(columns, PROPOSAL_COLUMNS)
        self.assertEqual([p["object"] for p in proposals], ["celular"])
        columns, frames = read_csv(version / "frames.csv")
        self.assertEqual(columns, FRAME_COLUMNS)
        self.assertEqual(len(frames), 2)
        coco = json.loads((version / "proposals_coco.json").read_text())
        self.assertEqual(len(coco["annotations"]), 1)
        meta = json.loads((version / "meta.json").read_text())
        self.assertEqual(meta["version"], "v1")
        self.assertTrue(meta["created_at"].endswith("Z"))
        self.assertEqual([d["detector"] for d in meta["detectors"]], ["coco", "yoloe"])
        self.assertEqual(meta["config"]["confidence"], 0.25)
        self.assertEqual(meta["counts"]["proposals_by_object"], {"celular": 1})
        self.assertEqual((meta["counts"]["frames"], meta["counts"]["unreadable"]), (2, 0))
        self.assertIn("proposals: 1", out)
        self.assertIn("pre-annotations written to", out)

    def test_existing_version_needs_overwrite(self):
        self.assertEqual(self.run_cli()[0], 0)
        code, _, err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("already exists; pass --overwrite", err)
        self.assertEqual(self.run_cli("--overwrite")[0], 0)

    def test_unsafe_output_is_checked_before_loading_models(self):
        calls = []
        code, _, err = self.run_cli("--output-dir", str(self.frames / "x"),
                                    factory=lambda config: calls.append(config) or self.detectors)
        self.assertEqual(code, 2)
        self.assertIn("inside the frames dir", err)
        self.assertEqual(calls, [])
        self.assertFalse((self.frames / "x").exists())

    def test_input_errors_are_checked_before_loading_models(self):
        redundancy = self.index.with_name("redundancy_index.csv")
        write_csv(redundancy, ["frame_id", "selected"], [{"frame_id": "A_f00000", "selected": "true"}])
        calls = []
        code, _, err = self.run_cli("--redundancy", str(redundancy),
                                    factory=lambda config: calls.append(config) or self.detectors)
        self.assertEqual(code, 2)
        self.assertIn("not in the redundancy index: A_f00012", err)
        self.assertEqual(calls, [])
        self.assertFalse(self.out.exists())

    def test_bad_frame_size_is_checked_before_loading_models(self):
        rows = [index_row("A", 0, width=0)]
        rows[0]["width"] = "wide"
        write_csv(self.index, INDEX_COLUMNS, rows)
        calls = []
        code, _, err = self.run_cli(factory=lambda config: calls.append(config) or self.detectors)
        self.assertEqual(code, 2)
        self.assertIn("A_f00000", err)
        self.assertEqual(calls, [])

    def test_bad_version_name(self):
        code, _, err = self.run_cli("--version", "../v1")
        self.assertEqual(code, 2)
        self.assertIn("invalid version", err)

    def test_unreadable_frame_exits_1_and_still_writes(self):
        (self.frames / "A" / "A_f00012.jpg").unlink()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("ERROR: unreadable frame A_f00012", err)
        self.assertTrue((self.out / "v1" / "meta.json").is_file())

    def test_detector_setup_error_exits_2_without_outputs(self):
        def broken(config):
            raise PreannotateError("ultralytics is not installed")
        code, _, err = self.run_cli(factory=broken)
        self.assertEqual(code, 2)
        self.assertIn("ERROR: ultralytics is not installed", err)
        self.assertFalse(self.out.exists())

    def test_missing_index_column_exits_2(self):
        write_csv(self.index, ["frame_id", "status"], [{"frame_id": "x", "status": "kept"}])
        code, _, err = self.run_cli()
        self.assertEqual(code, 2)
        self.assertIn("frames index is missing columns", err)

    def test_limit(self):
        code, out, err = self.run_cli("--limit", "1")
        self.assertEqual(code, 0, err)
        self.assertEqual(len(read_csv(self.out / "v1" / "frames.csv")[1]), 1)

    def test_sam3_proposals_and_meta(self):
        config = self.index.with_name("config.json")
        config.write_text(json.dumps({
            "confidence": 0.25, "imgsz": 640, "device": None,
            "detectors": {"coco": {"weights": "c.pt"}, "yoloe": {"weights": "e.pt"},
                          "sam3": {"weights": "sam3.pt", "objects": ["escoba"]}}}))
        sam3 = FakeDetector("sam3", {"A_f00012.jpg": [Detection("broom", 0.7, 5, 5, 40, 200)]})
        configs = []
        code, out, err = self.run_cli("--config", str(config), factory=lambda c: configs.append(c)
                                      or [*self.detectors, sam3])
        self.assertEqual(code, 0, err)
        self.assertEqual(configs[0].sam3_objects, ("escoba",))
        _, proposals = read_csv(self.out / "v1" / "proposals.csv")
        self.assertEqual([(p["frame_id"], p["object"], p["detector"], p["query"])
                          for p in proposals],
                         [("A_f00000", "celular", "coco", "cell phone"),
                          ("A_f00012", "escoba", "sam3", "broom")])
        meta = json.loads((self.out / "v1" / "meta.json").read_text())
        self.assertEqual([d["detector"] for d in meta["detectors"]], ["coco", "yoloe", "sam3"])
        self.assertEqual(meta["config"]["detectors"]["sam3"],
                         {"weights": "sam3.pt", "objects": ["escoba"]})
        self.assertEqual(meta["counts"]["proposals_by_detector"],
                         {"coco": 1, "yoloe": 0, "sam3": 1})
        self.assertIn("proposals by detector: coco 1, yoloe 0, sam3 1", out)

    def test_help_mentions_the_optional_sam3_detector(self):
        out = StringIO()
        with redirect_stdout(out), self.assertRaises(SystemExit):
            main(["--help"])
        self.assertIn("sam3", out.getvalue())
        self.assertIn("SAM 3", out.getvalue())


class BuildDetectorsTest(unittest.TestCase):
    def test_missing_ultralytics_gives_install_hint(self):
        config = PreannotateConfig.from_dict({
            "confidence": 0.25, "imgsz": 640, "device": None,
            "detectors": {"coco": {"weights": "a.pt"}}})
        with mock.patch.dict(sys.modules, {"ultralytics": None}):
            with self.assertRaises(PreannotateError) as ctx:
                build_detectors(config)
        self.assertIn("pip install ultralytics", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
