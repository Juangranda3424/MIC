"""ONP/weapon overlap check (S11): IoU pairs, config threshold, gate, summary and report."""

from __future__ import annotations

import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

from ml.data_cleaning.s07_quality.cli import main
from ml.data_cleaning.s07_quality.domain import metrics as m
from ml.data_cleaning.s07_quality.domain.config import QualityConfig
from ml.data_cleaning.s07_quality.domain.errors import QualityError

from .helpers import BOX_COLUMNS, Dataset, box, frame, write_csv

ONP = "objeto_no_peligroso"
GUN = "arma_de_fuego"
KNIFE = "cuchillo"


def onp(frame_id: str = "v1_f00000", x: float = 0.0, width: float = 20.0,
        obj: str = "celular", split: str = "train"):
    return box(frame_id, split=split, class_name=ONP, x=x, y=0.0, width=width, height=10.0,
               original_class=obj)


def weapon(frame_id: str = "v1_f00000", x: float = 0.0, width: float = 10.0,
           class_name: str = GUN, split: str = "train"):
    return box(frame_id, split=split, class_name=class_name, x=x, y=0.0, width=width,
               height=10.0, original_class="handgun")


class OverlapMetricTest(unittest.TestCase):
    """``onp`` is 20x10 at the origin: a weapon of width w at the origin has IoU w / 20."""

    def overlap(self, boxes, frames=None, threshold: float = 0.5) -> dict:
        frames = frames or [frame("v1_f00000"), frame("v1_f00001")]
        return m.onp_weapon_overlap(frames, boxes, threshold)

    def test_iou_of_pixel_boxes(self):
        self.assertEqual(m.box_iou(onp(), weapon(width=10.0)), 0.5)
        self.assertEqual(m.box_iou(onp(), weapon(x=20.0)), 0.0)
        self.assertAlmostEqual(m.box_iou(onp(), weapon(x=10.0, width=20.0)), 100 / 300)

    def test_above_threshold_warns_with_details(self):
        result = self.overlap([onp(), weapon(width=15.0)])
        self.assertEqual(result["pairs"], 1)
        self.assertEqual(result["frames"], 1)
        self.assertEqual(result["per_split"], {"train": 1, "val": 0, "test": 0})
        self.assertEqual(result["examples"], [{"frame_id": "v1_f00000", "split": "train",
                                               "onp_object": "celular", "weapon_class": GUN,
                                               "iou": 0.75}])
        self.assertTrue(result["applicable"])
        self.assertEqual(result["iou_threshold"], 0.5)

    def test_equal_to_threshold_warns(self):
        self.assertEqual(self.overlap([onp(), weapon(width=10.0)])["pairs"], 1)

    def test_below_threshold_does_not_warn(self):
        result = self.overlap([onp(), weapon(width=8.0)])
        self.assertEqual((result["pairs"], result["examples"]), (0, []))
        self.assertTrue(result["applicable"])

    def test_different_frames_do_not_pair(self):
        self.assertEqual(self.overlap([onp("v1_f00000"), weapon("v1_f00001", width=20.0)])
                         ["pairs"], 0)

    def test_onp_vs_onp_and_weapon_vs_weapon_do_not_pair(self):
        self.assertEqual(self.overlap([onp(), onp(obj="botella")])["pairs"], 0)
        self.assertEqual(self.overlap([weapon(width=20.0), weapon(width=20.0,
                                                                  class_name=KNIFE)])["pairs"],
                         0)

    def test_multiple_pairs_per_frame_and_split(self):
        frames = [frame("a_f0"), frame("b_f0", split="val")]
        boxes = [onp("a_f0"), weapon("a_f0", width=20.0), weapon("a_f0", width=12.0,
                                                                 class_name=KNIFE),
                 onp("b_f0", obj="paraguas", split="val"),
                 weapon("b_f0", width=20.0, split="val")]
        result = self.overlap(boxes, frames)
        self.assertEqual(result["pairs"], 3)
        self.assertEqual(result["frames"], 2)
        self.assertEqual(result["per_split"], {"train": 2, "val": 1, "test": 0})
        self.assertEqual([(e["frame_id"], e["onp_object"], e["weapon_class"], e["iou"])
                          for e in result["examples"]],
                         [("a_f0", "celular", GUN, 1.0), ("a_f0", "celular", KNIFE, 0.6),
                          ("b_f0", "paraguas", GUN, 1.0)])

    def test_examples_capped(self):
        frames = [frame(f"v_f{i}") for i in range(m.MAX_EXAMPLES + 2)]
        boxes = [b for f in frames for b in (onp(f.frame_id), weapon(f.frame_id, width=20.0))]
        result = self.overlap(boxes, frames)
        self.assertEqual(result["pairs"], m.MAX_EXAMPLES + 2)
        self.assertEqual(len(result["examples"]), m.MAX_EXAMPLES)

    def test_only_given_frames_are_considered(self):
        self.assertEqual(self.overlap([onp("x_f0"), weapon("x_f0", width=20.0)])["pairs"], 0)

    def test_without_onp_boxes_not_applicable(self):
        result = self.overlap([weapon(width=20.0)])
        self.assertEqual((result["applicable"], result["pairs"], result["onp_boxes"]),
                         (False, 0, 0))


class OverlapConfigTest(unittest.TestCase):
    def test_default_and_round_trip(self):
        config = QualityConfig.from_dict({})
        self.assertEqual(config.onp_overlap_iou, 0.5)
        self.assertEqual(config.to_dict()["onp_overlap"], {"iou_threshold": 0.5})
        custom = QualityConfig.from_dict({"onp_overlap": {"iou_threshold": 1}})
        self.assertEqual(custom.onp_overlap_iou, 1.0)
        self.assertEqual(QualityConfig.from_dict(custom.to_dict()), custom)
        gate = next(g for g in config.gates if g.id == "onp_weapon_overlap")
        self.assertEqual((gate.severity, gate.params), ("warning", {}))

    def test_invalid_threshold(self):
        for value in (0, 0.0, -0.1, 1.01, True, "0.5", None):
            with self.subTest(value=value), self.assertRaises(QualityError) as ctx:
                QualityConfig.from_dict({"onp_overlap": {"iou_threshold": value}})
            self.assertEqual(str(ctx.exception),
                             f"config: 'iou_threshold' must be a number in (0, 1], "
                             f"got {value!r}")
        with self.assertRaises(QualityError):
            QualityConfig.from_dict({"onp_overlap": {"other": 1}})
        with self.assertRaises(QualityError):
            QualityConfig.from_dict({"onp_overlap": []})


BASE_SUMMARY = [
    "frames 12 in 6 videos, boxes 6, selected frames 12",
    "background train: 2/4 (50.0%)",
    "background val: 2/4 (50.0%)",
    "background test: 2/4 (50.0%)",
    "sufficiency arma_de_fuego: train 2 images / 2 instances, gap 1498 / 9998",
    "tiny boxes: 0 (0.0%)",
    "luma: mean 50.0, std between frames 10.0, std between videos 0.0",
    "integrity errors: 0",
    "onp/weapon overlap (IoU >= 0.5): not applicable (no objeto_no_peligroso boxes)",
    "gates: 5 pass, 4 warn, 0 blocking fail",
    "  [PASS] integrity (blocking): 0 errors (max 0)",
    "  [PASS] class_in_every_split (blocking): 1 class(es) with boxes in every split",
    "  [PASS] no_empty_split (blocking): every split has frames",
    "  [WARN] background_share (warning): outside range: train 50.0%, val 50.0%, test 50.0%",
    "  [WARN] sufficiency (warning): arma_de_fuego: 1498 images, 9998 instances short",
    "  [PASS] tiny_boxes (warning): 0.0% tiny (max 20.0%)",
    "  [WARN] flags_calibrated (warning): flags not calibrated (all thresholds null)",
    "  [WARN] anonymization (warning): NOT DONE: exports contain faces; not for delivery",
    "  [PASS] onp_weapon_overlap (warning): not applicable: no objeto_no_peligroso boxes",
]
BASE_METRIC_KEYS = {"schema_version", "inputs", "counts", "coverage", "sufficiency",
                    "background_share", "background_target_pct", "boxes", "lighting",
                    "background_complexity", "integrity", "process", "annotation_quality",
                    "gates", "gate_summary", "runtime_s"}


class OverlapCliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Dataset(Path(self._tmp.name))
        self.out = Path(self._tmp.name) / "reports"

    def run_cli(self, *extra: str) -> tuple[int, str, str]:
        d = self.data
        argv = ["--manifest", str(d.manifest), "--assignment", str(d.assignment),
                "--index", str(d.index), "--frames-dir", str(d.frames_dir),
                "--labels-dir", str(d.labels_dir), "--extract-config", str(d.extract_config),
                "--redundancy", str(d.redundancy), "--output-dir", str(self.out), *extra]
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def summary(self, out: str) -> list[str]:
        return [line for line in out.splitlines()
                if not line.startswith(("metrics written", "report written"))]

    def add_onp_boxes(self) -> None:
        """ONP boxes in the 64x48 frames over the 32x24 gun box at (8, 8):
        train IoU 1.0, val IoU 0.5 (equal), test no overlap."""
        columns = BOX_COLUMNS + ["box_source", "original_class"]
        boxes = [dict(r, box_source="native", original_class="handgun")
                 for r in self.data.box_rows]
        added = {"G_train_f00000": ("8.00", "32.00", "celular"),
                 "G_val_f00001": ("8.00", "16.00", "paraguas"),
                 "G_test_f00000": ("40.00", "16.00", "botella")}
        for frame_id, (x, width, obj) in added.items():
            gun = next(r for r in boxes if r["frame_id"] == frame_id)
            boxes.append(dict(gun, box_id=f"{frame_id}_b01", class_name=ONP, x_min=x,
                              width=width, source_annotation_id="", box_source="onp_review",
                              original_class=obj))
        frames = [dict(r, box_count="2") if r["frame_id"] in added else r
                  for r in self.data.label_frame_rows]
        self.data.write_labels(frames, [])
        write_csv(self.data.labels_dir / "boxes.csv", columns, boxes)

    def test_without_onp_boxes_report_unchanged_apart_from_new_section(self):
        code, out, err = self.run_cli()
        self.assertEqual((code, err), (0, ""))
        self.assertEqual(self.summary(out), BASE_SUMMARY)
        metrics = json.loads((self.out / "metrics.json").read_text())
        self.assertEqual(set(metrics) - BASE_METRIC_KEYS, {"onp_weapon_overlap"})
        self.assertEqual(metrics["onp_weapon_overlap"],
                         {"iou_threshold": 0.5, "applicable": False, "onp_boxes": 0,
                          "weapon_boxes": 6, "pairs": 0, "frames": 0,
                          "per_split": {"train": 0, "val": 0, "test": 0}, "examples": []})
        self.assertEqual(metrics["gates"][-1]["id"], "onp_weapon_overlap")
        html = (self.out / "quality_report.html").read_text()
        self.assertIn("<h2>ONP / weapon overlap</h2>", html)
        self.assertIn("Not applicable: no objeto_no_peligroso boxes.", html)

    def test_overlaps_warn_without_failing(self):
        self.add_onp_boxes()
        code, out, err = self.run_cli()
        self.assertEqual((code, err), (0, ""))
        lines = self.summary(out)
        self.assertIn("onp/weapon overlap (IoU >= 0.5): 2 pair(s) in 2 frame(s) "
                      "(train 1, val 1, test 0)", lines)
        self.assertIn("  [WARN] onp_weapon_overlap (warning): 2 pair(s) with IoU >= 0.5 "
                      "in 2 frame(s): train 1, val 1, test 0", lines)
        self.assertIn("integrity errors: 0", lines)
        metrics = json.loads((self.out / "metrics.json").read_text())
        overlap = metrics["onp_weapon_overlap"]
        self.assertEqual((overlap["applicable"], overlap["onp_boxes"], overlap["pairs"]),
                         (True, 3, 2))
        self.assertEqual([(e["frame_id"], e["onp_object"], e["weapon_class"], e["iou"])
                          for e in overlap["examples"]],
                         [("G_train_f00000", "celular", GUN, 1.0),
                          ("G_val_f00001", "paraguas", GUN, 0.5)])
        html = (self.out / "quality_report.html").read_text()
        self.assertIn("READY WITH WARNINGS", html)
        self.assertIn("<td>G_val_f00001</td><td>val</td><td>paraguas</td>"
                      "<td>arma_de_fuego</td><td>0.5</td>", html)

    def test_threshold_from_config(self):
        self.add_onp_boxes()
        config = Path(self._tmp.name) / "gates.json"
        config.write_text(json.dumps({"onp_overlap": {"iou_threshold": 0.6}}))
        code, out, _ = self.run_cli("--config", str(config))
        self.assertEqual(code, 0)
        self.assertIn("onp/weapon overlap (IoU >= 0.6): 1 pair(s) in 1 frame(s) "
                      "(train 1, val 0, test 0)", self.summary(out))

    def test_invalid_threshold_exits_2(self):
        config = Path(self._tmp.name) / "gates.json"
        config.write_text(json.dumps({"onp_overlap": {"iou_threshold": 0}}))
        code, out, err = self.run_cli("--config", str(config))
        self.assertEqual(code, 2)
        self.assertEqual(out, "")
        self.assertEqual(err, "ERROR: config: 'iou_threshold' must be a number in (0, 1], "
                              "got 0\n")
        self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
