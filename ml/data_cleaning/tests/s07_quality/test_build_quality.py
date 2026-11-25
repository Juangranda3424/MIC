"""Application tests: joining inputs, integrity checks, optional inputs, metrics schema."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.common.csv_io import read_table
from ml.data_cleaning.s07_quality.application.build_quality import (
    METRICS_KEYS, QualityInputs, build_quality, summary_lines,
)
from ml.data_cleaning.s07_quality.domain.config import QualityConfig

from .helpers import Dataset


class BuildQualityTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Dataset(Path(self._tmp.name))

    def inputs(self, **overrides) -> QualityInputs:
        d = self.data
        values = dict(
            index_rows=read_table(d.index)[1], manifest_rows=read_table(d.manifest)[1],
            assignment_rows=read_table(d.assignment)[1],
            label_frame_rows=read_table(d.labels_dir / "frames.csv")[1],
            box_rows=read_table(d.labels_dir / "boxes.csv")[1], label_meta={"version": "v1"},
            redundancy_rows=read_table(d.redundancy)[1],
            extract_flags={"min_sharpness": None, "min_luma": None, "max_saturated_pct": None},
            frames_dir=d.frames_dir)
        values.update(overrides)
        return QualityInputs(**values)

    def build(self, edge_meter=None, **overrides):
        return build_quality(self.inputs(**overrides), QualityConfig.from_dict({}), edge_meter)

    def test_healthy_dataset(self):
        result = self.build()
        self.assertTrue(set(METRICS_KEYS) <= set(result.metrics))
        self.assertEqual(result.metrics["counts"]["frames"], 12)
        self.assertEqual(result.metrics["counts"]["boxes"], 6)
        self.assertEqual(result.metrics["integrity"]["total_errors"], 0)
        self.assertAlmostEqual(result.metrics["background_share"]["train"]["pct"], 50.0)
        self.assertEqual(result.metrics["coverage"]["camera_id"]["C1"]["all"]["videos"], 6)
        self.assertFalse(result.blocking_failed)
        statuses = {g.id: g.status for g in result.gates}
        self.assertEqual(statuses["anonymization"], "warn")
        self.assertEqual(statuses["flags_calibrated"], "warn")
        self.assertTrue(any("gates" in line for line in summary_lines(result)))

    def test_process_status(self):
        process = self.build().metrics["process"]
        self.assertFalse(process["flags"]["calibrated"])
        self.assertTrue(process["redundancy"]["given"])
        self.assertEqual(process["redundancy"]["redundant"], 6)
        self.assertFalse(process["redundancy"]["applied"])
        self.assertFalse(process["anonymization"]["done"])
        self.assertIn("not for delivery", process["anonymization"]["note"])
        self.assertIn("not measured yet",
                      self.build().metrics["annotation_quality"]["status"])

    def test_redundancy_selected_reduces_selected_counts(self):
        rows = read_table(self.data.redundancy)[1]
        for row in rows:
            if row["redundant"] == "true":
                row["selected"] = "false"
        metrics = self.build(redundancy_rows=rows).metrics
        self.assertTrue(metrics["process"]["redundancy"]["applied"])
        self.assertEqual(metrics["counts"]["selected_frames"], 6)
        train = metrics["sufficiency"]["arma_de_fuego"]["per_split"]["train"]
        self.assertEqual((train["instances"], train["selected_instances"]), (2, 1))

    def test_optional_inputs_absent(self):
        metrics = self.build(redundancy_rows=None, extract_flags=None, label_meta=None).metrics
        self.assertFalse(metrics["process"]["redundancy"]["given"])
        self.assertIsNone(metrics["process"]["flags"]["calibrated"])
        self.assertEqual(metrics["counts"]["selected_frames"], 12)
        self.assertFalse(metrics["background_complexity"]["measured"])

    def test_calibrated_flags(self):
        flags = {"min_sharpness": 50.0, "min_luma": None, "max_saturated_pct": None}
        self.assertTrue(self.build(extract_flags=flags).metrics["process"]["flags"]["calibrated"])

    def test_integrity_errors_block(self):
        (self.data.frames_dir / self.data.index_rows[0]["rel_path"]).unlink()
        label_frames = [dict(r) for r in self.data.label_frame_rows]
        label_frames[1]["label_state"] = "unlabeled"
        label_frames.append(dict(label_frames[0], frame_id="ghost"))
        boxes = [dict(r) for r in self.data.box_rows]
        boxes[0]["width"] = "60.00"  # 8 + 60 > 64
        assignment = [dict(r) for r in read_table(self.data.assignment)[1]]
        assignment[0]["split"] = "val"
        result = self.build(label_frame_rows=label_frames, box_rows=boxes,
                            assignment_rows=assignment)
        errors = result.metrics["integrity"]["errors"]
        self.assertEqual(errors["missing_files"], 1)
        self.assertEqual(errors["unlabeled_frames"], 1)
        self.assertEqual(errors["labels_unknown_frames"], 1)
        self.assertEqual(errors["out_of_bounds_boxes"], 1)
        self.assertEqual(errors["split_mismatch"], 2)  # both frames of the first video
        self.assertTrue(result.blocking_failed)

    def test_unlabeled_counts_only_selected_frames(self):
        redundancy = read_table(self.data.redundancy)[1]
        label_frames = [dict(r) for r in self.data.label_frame_rows]
        dropped = next(r for r in redundancy if r["redundant"] == "true")
        dropped["selected"] = "false"
        kept = next(r for r in label_frames if r["frame_id"] != dropped["frame_id"])
        for row in label_frames:
            if row["frame_id"] in (dropped["frame_id"], kept["frame_id"]):
                row["label_state"] = "unlabeled"
        result = self.build(label_frame_rows=label_frames, redundancy_rows=redundancy)
        integrity = result.metrics["integrity"]
        self.assertEqual(integrity["errors"]["unlabeled_frames"], 1)
        self.assertEqual(integrity["examples"]["unlabeled_frames"], [kept["frame_id"]])
        self.assertEqual(result.metrics["counts"]["label_states"]["unlabeled"], 2)

    def test_frame_without_label_row(self):
        label_frames = self.data.label_frame_rows[1:]
        errors = self.build(label_frame_rows=label_frames).metrics["integrity"]["errors"]
        self.assertEqual(errors["frames_without_labels"], 1)

    def test_discarded_frames_reported_not_counted(self):
        index = [dict(r) for r in self.data.index_rows]
        index.append(dict(index[0], frame_id="x_f1", status="discarded", discard_reason="black"))
        metrics = self.build(index_rows=index).metrics
        self.assertEqual(metrics["integrity"]["discarded_by_reason"], {"black": 1})
        self.assertEqual(metrics["counts"]["frames"], 12)

    def test_edge_density_with_meter(self):
        def meter(path: Path) -> float:
            if path.name.endswith("_f00001.jpg") and "N_test" in path.name:
                raise OSError("broken")
            return 0.25

        metrics = self.build(edge_meter=meter).metrics
        complexity = metrics["background_complexity"]
        self.assertTrue(complexity["measured"])
        self.assertAlmostEqual(complexity["overall"]["mean"], 0.25)
        self.assertIn("C1", complexity["per_camera"])
        self.assertEqual(metrics["integrity"]["errors"]["unreadable_frames"], 1)


if __name__ == "__main__":
    unittest.main()
