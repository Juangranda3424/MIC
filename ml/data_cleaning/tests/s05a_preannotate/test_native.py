"""Native ONP boxes of the dataset labels as proposals (detector ``native``)."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.common.profile import load_profile
from ml.data_cleaning.s05_import_labels.application.native_onp import NativeOnp, NativeOnpBox
from ml.data_cleaning.s05a_preannotate.application.preannotate import (
    PROPOSAL_COLUMNS, build_meta, coco_document, preannotate, summary_lines,
)
from ml.data_cleaning.s05a_preannotate.cli import main
from ml.data_cleaning.s05a_preannotate.domain.config import PreannotateConfig
from ml.data_cleaning.s05a_preannotate.domain.errors import PreannotateError
from ml.data_cleaning.s05a_preannotate.domain.proposals import (
    NATIVE, Detection, native_proposal, to_proposal,
)
from ml.data_cleaning.tests.s05_import_labels.helpers import voc_xml

from .helpers import FakeDetector, index_row, read_csv, touch_frames, write_csv

CONFIG = PreannotateConfig.from_dict({
    "confidence": 0.25, "imgsz": 640, "device": None,
    "detectors": {"coco": {"weights": "a.pt"}, "yoloe": {"weights": "b.pt"}}})
A0, A12 = "A_f00000", "A_f00012"


class NativeProposalTest(unittest.TestCase):
    def test_native_proposal_fields(self):
        p = native_proposal(NativeOnpBox("billete", "billete", 10, 20, 30, 40))
        self.assertEqual((p.object_key, p.class_name, p.detector, p.query, p.confidence),
                         ("billete", "objeto_no_peligroso", "native", "billete", 1.0))
        self.assertEqual((p.x, p.y, p.width, p.height), (10, 20, 30, 40))

    def test_query_is_the_raw_class(self):
        p = native_proposal(NativeOnpBox("celular", "smartphone", 1, 1, 5, 5))
        self.assertEqual((p.object_key, p.query), ("celular", "smartphone"))

    def test_unknown_object_is_an_error(self):
        with self.assertRaises(PreannotateError):
            native_proposal(NativeOnpBox("zeppelin", "x", 1, 1, 5, 5))

    def test_native_is_not_a_catalog_detector(self):
        self.assertEqual(NATIVE, "native")
        with self.assertRaises(PreannotateError):
            to_proposal("native", Detection("smartphone", 1.0, 0, 0, 5, 5), 640, 480, 0.25)
        self.assertEqual(to_proposal("coco", Detection("cell phone", 0.8, 0, 0, 5, 5), 640, 480,
                                     0.25).detector, "coco")


class PreannotateNativeTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.frames = Path(tmp.name) / "frames"
        self.rows = [index_row("A", 0), index_row("A", 12)]
        touch_frames(self.frames, self.rows)
        self.coco = FakeDetector("coco", {"A_f00000.jpg": [
            Detection("cell phone", 0.9, 10, 10, 30, 50)]})
        self.native = NativeOnp(boxes={A0: [NativeOnpBox("billete", "billete", 5, 6, 20, 10)],
                                       A12: [NativeOnpBox("celular", "smartphone", 1, 2, 3, 4)]},
                                missing_files=1, dropped=2)

    def run_stage(self, native=None, **kwargs):
        return preannotate(self.rows, self.frames, [self.coco], CONFIG, native=native, **kwargs)

    def test_native_boxes_are_proposals_after_the_detector_ones(self):
        result = self.run_stage(self.native)
        self.assertEqual([(p["frame_id"], p["object"], p["detector"], p["query"],
                           p["confidence"]) for p in result.proposals],
                         [(A0, "celular", "coco", "cell phone", "0.9000"),
                          (A0, "billete", "native", "billete", "1.0000"),
                          (A12, "celular", "native", "smartphone", "1.0000")])
        self.assertEqual([r["proposal_count"] for r in result.frames], ["2", "1"])
        native = result.proposals[1]
        self.assertEqual((native["x_min"], native["y_min"], native["width"], native["height"]),
                         ("5.00", "6.00", "20.00", "10.00"))
        self.assertEqual((native["img_width"], native["img_height"]), ("640", "480"))

    def test_native_boxes_ignore_the_detector_confidence_filter(self):
        strict = PreannotateConfig.from_dict({
            "confidence": 0.99, "imgsz": 640, "device": None,
            "detectors": {"coco": {"weights": "a.pt"}}})
        result = preannotate(self.rows, self.frames, [self.coco], strict, native=self.native)
        self.assertEqual([p["detector"] for p in result.proposals], ["native", "native"])
        self.assertEqual(result.dropped_low_confidence, 1)

    def test_only_selected_frames_and_limit_take_part(self):
        result = self.run_stage(self.native, limit=1)
        self.assertEqual({p["frame_id"] for p in result.proposals}, {A0})

    def test_unreadable_frame_gets_no_proposals(self):
        (self.frames / "A" / "A_f00012.jpg").unlink()
        result = self.run_stage(self.native)
        self.assertEqual({p["frame_id"] for p in result.proposals}, {A0})

    def test_outputs_record_the_source(self):
        result = self.run_stage(self.native)
        document = coco_document(result)
        self.assertEqual([(a["detector"], a["score"]) for a in document["annotations"]],
                         [("coco", 0.9), ("native", 1.0), ("native", 1.0)])
        meta = build_meta(result, CONFIG, "v1", "2026-12-16T00:00:00Z", {})
        self.assertEqual(meta["counts"]["proposals_by_detector"], {"coco": 1, "native": 2})
        self.assertEqual(meta["counts"]["proposals_by_object"], {"celular": 2, "billete": 1})
        self.assertEqual([d["detector"] for d in meta["detectors"]], ["coco"])
        self.assertEqual((meta["native"]["missing_label_files"], meta["native"]["dropped_small"]),
                         (1, 2))
        self.assertIn("proposals by detector: coco 1, native 2", summary_lines(result, CONFIG))

    def test_without_native_nothing_changes(self):
        base = self.run_stage()
        self.assertEqual([p["detector"] for p in base.proposals], ["coco"])
        meta = build_meta(base, CONFIG, "v1", "2026-12-16T00:00:00Z", {})
        self.assertNotIn("native", meta)
        self.assertEqual(meta["counts"]["proposals_by_detector"], {"coco": 1})
        self.assertFalse(any("native" in line for line in summary_lines(base, CONFIG)))


class NativeDuplicateTest(unittest.TestCase):
    """A detector box over any native box (IoU >= 0.5) is dropped."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.frames = Path(tmp.name) / "frames"
        self.rows = [index_row("A", 0)]
        touch_frames(self.frames, self.rows)
        self.native = NativeOnp(boxes={A0: [NativeOnpBox("celular", "smartphone", 10, 10, 40, 40)]})

    def run_stage(self, *detections, native="default"):
        coco = FakeDetector("coco", {"A_f00000.jpg": list(detections)})
        return preannotate(self.rows, self.frames, [coco], CONFIG,
                           native=self.native if native == "default" else native)

    def test_same_object_over_a_native_box_is_dropped(self):
        result = self.run_stage(Detection("cell phone", 0.9, 12, 12, 52, 52))
        self.assertEqual([(p["object"], p["detector"]) for p in result.proposals],
                         [("celular", "native")])
        self.assertEqual(result.frames[0]["proposal_count"], "1")
        self.assertEqual(result.dropped_native_duplicate, 1)
        meta = build_meta(result, CONFIG, "v1", "2026-12-17T00:00:00Z", {})
        self.assertEqual(meta["counts"]["dropped_native_duplicate"], 1)
        self.assertEqual(meta["counts"]["proposals_by_detector"], {"coco": 0, "native": 1})
        self.assertIn("dropped as native duplicates (IoU >= 0.5 with a native box): 1",
                      summary_lines(result, CONFIG))

    def test_other_object_over_a_native_box_is_dropped(self):
        result = self.run_stage(Detection("bottle", 0.9, 10, 10, 50, 50))
        self.assertEqual([(p["object"], p["detector"]) for p in result.proposals],
                         [("celular", "native")])
        self.assertEqual(result.dropped_native_duplicate, 1)

    def test_small_overlap_or_far_box_is_kept(self):
        result = self.run_stage(Detection("cell phone", 0.8, 30, 30, 70, 70),
                                Detection("bottle", 0.9, 200, 200, 240, 260))
        self.assertEqual([(p["object"], p["detector"]) for p in result.proposals],
                         [("celular", "coco"), ("botella", "coco"), ("celular", "native")])
        self.assertEqual(result.dropped_native_duplicate, 0)

    def test_without_native_no_duplicate_count_is_reported(self):
        result = self.run_stage(Detection("cell phone", 0.9, 12, 12, 52, 52), native=None)
        self.assertEqual([p["detector"] for p in result.proposals], ["coco"])
        meta = build_meta(result, CONFIG, "v1", "2026-12-17T00:00:00Z", {})
        self.assertNotIn("dropped_native_duplicate", meta["counts"])
        self.assertFalse(any("duplicate" in line for line in summary_lines(result, CONFIG)))


class NativeCliTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.frames, self.out = self.base / "frames", self.base / "pre"
        self.raw = self.base / "raw"
        self.raw.mkdir()
        self.profile = self.base / "sohas.json"
        data = load_profile("mock_attack").to_dict()
        data["onp_native_labels"] = {"smartphone": "celular"}
        self.profile.write_text(json.dumps(data))
        self.plain = self.base / "plain.json"
        self.plain.write_text(json.dumps(load_profile("mock_attack").to_dict()))
        seg = "Cam1-From09-23-00To10-03-25_Segment_0_x264"
        (self.raw / f"{seg}_frame_1.xml").write_text(voc_xml(
            (1280, 960), [("Handgun", (1, 1, 9, 9)), ("smartphone", (100, 200, 300, 400))]))
        rows = [index_row(seg, 1), index_row(seg, 2)]
        self.frame_id = rows[0]["frame_id"]
        self.index = self.base / "frames_index.csv"
        write_csv(self.index, ["frame_id", "video_id", "split", "category", "source_frame",
                               "rel_path", "width", "height", "status"], rows)
        touch_frames(self.frames, rows)
        self.manifest = self.base / "manifest.csv"
        write_csv(self.manifest, ["video_id", "rel_path", "source_category"],
                  [{"video_id": seg, "rel_path": ".", "source_category": ""}])
        self.detectors = [FakeDetector("coco"), FakeDetector("yoloe")]
        self.factory_calls = []

    def run_cli(self, *extra: str) -> tuple[int, str, str]:
        argv = ["--index", str(self.index), "--frames-dir", str(self.frames),
                "--output-dir", str(self.out), *extra]
        out, err = StringIO(), StringIO()

        def factory(config):
            self.factory_calls.append(config)
            return self.detectors
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv, detector_factory=factory)
        return code, out.getvalue(), err.getvalue()

    def native_args(self, profile=None):
        return ["--profile", str(profile or self.profile), "--input", str(self.raw),
                "--manifest", str(self.manifest)]

    def test_native_boxes_of_the_label_files_become_proposals(self):
        code, out, err = self.run_cli(*self.native_args())
        self.assertEqual(code, 0, err)
        columns, rows = read_csv(self.out / "v1" / "proposals.csv")
        self.assertEqual(columns, PROPOSAL_COLUMNS)
        (row,) = rows
        self.assertEqual((row["frame_id"], row["object"], row["detector"], row["query"],
                          row["confidence"]), (self.frame_id, "celular", "native",
                                               "smartphone", "1.0000"))
        # image 640x480 declared 1280x960: scaled by 0.5
        self.assertEqual((row["x_min"], row["y_min"], row["width"], row["height"]),
                         ("50.00", "100.00", "100.00", "100.00"))
        meta = json.loads((self.out / "v1" / "meta.json").read_text())
        self.assertEqual(meta["counts"]["proposals_by_detector"], {"coco": 0, "yoloe": 0,
                                                                   "native": 1})
        self.assertEqual(meta["inputs"]["native"], {
            "profile": "mock_attack", "input": str(self.raw.resolve()),
            "manifest": str(self.manifest.resolve())})
        self.assertEqual(meta["native"]["labels"], {"smartphone": "celular"})
        self.assertEqual(meta["native"]["missing_label_files"], 1)  # frame 2 has no xml
        self.assertIn("proposals by detector: coco 0, yoloe 0, native 1", out)

    def test_partial_native_inputs_fail_before_loading_models(self):
        for extra in (["--profile", str(self.profile)], ["--input", str(self.raw)],
                      ["--manifest", str(self.manifest)]):
            with self.subTest(extra=extra):
                code, _, err = self.run_cli(*extra)
                self.assertEqual(code, 2)
                self.assertIn("--profile, --input and --manifest", err)
        self.assertEqual(self.factory_calls, [])
        self.assertFalse(self.out.exists())

    def test_profile_without_onp_native_labels_is_an_error(self):
        code, _, err = self.run_cli(*self.native_args(self.plain))
        self.assertEqual(code, 2)
        self.assertIn("onp_native_labels", err)
        self.assertEqual(self.factory_calls, [])

    def test_invalid_label_file_fails_before_loading_models(self):
        for path in self.raw.glob("*.xml"):
            path.write_text("<annotation>")
        code, _, err = self.run_cli(*self.native_args())
        self.assertEqual(code, 2)
        self.assertIn("not well-formed", err)
        self.assertEqual(self.factory_calls, [])

    def test_without_the_inputs_the_run_is_unchanged(self):
        code, _, err = self.run_cli()
        self.assertEqual(code, 0, err)
        self.assertEqual(read_csv(self.out / "v1" / "proposals.csv")[1], [])
        meta = json.loads((self.out / "v1" / "meta.json").read_text())
        self.assertNotIn("native", meta)
        self.assertNotIn("native", meta["inputs"])
        self.assertEqual(set(meta["inputs"]), {"index", "frames_dir", "redundancy", "limit"})
