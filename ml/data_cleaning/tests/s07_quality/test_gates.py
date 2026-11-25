"""Gate evaluation tests: pass / fail / warn and the blocking decision."""

from __future__ import annotations

import copy
import unittest

from ml.data_cleaning.s07_quality.domain.config import QualityConfig
from ml.data_cleaning.s07_quality.domain.gates import blocking_failed, evaluate_gates, gate_summary


def _split(instances: int) -> dict:
    return {"images": instances, "instances": instances, "selected_images": instances,
            "selected_instances": instances}


HEALTHY = {
    "integrity": {"total_errors": 0},
    "sufficiency": {"arma_de_fuego": {
        "per_split": {"train": _split(5), "val": _split(2), "test": _split(2)},
        "gap_images": 0, "gap_instances": 0}},
    "background_share": {s: {"frames": 10, "in_range": True, "pct": 5.0}
                         for s in ("train", "val", "test")},
    "boxes": {"count": 9, "tiny": {"count": 0, "pct": 0.0}},
    "process": {"flags": {"calibrated": True}, "anonymization": {"done": True}},
    "onp_weapon_overlap": {"iou_threshold": 0.5, "applicable": True, "pairs": 0, "frames": 0,
                           "per_split": {"train": 0, "val": 0, "test": 0}},
}


def statuses(metrics: dict) -> dict:
    return {r.id: r.status for r in evaluate_gates(metrics, QualityConfig.from_dict({}))}


class GatesTest(unittest.TestCase):
    def test_healthy_metrics_pass_every_gate(self):
        result = statuses(HEALTHY)
        self.assertEqual(set(result.values()), {"pass"})
        self.assertEqual(len(result), 9)

    def test_blocking_failures(self):
        metrics = copy.deepcopy(HEALTHY)
        metrics["integrity"]["total_errors"] = 1
        metrics["sufficiency"]["arma_de_fuego"]["per_split"]["val"] = _split(0)
        metrics["background_share"]["test"]["frames"] = 0
        result = statuses(metrics)
        for gate in ("integrity", "class_in_every_split", "no_empty_split"):
            self.assertEqual(result[gate], "fail", gate)
        results = evaluate_gates(metrics, QualityConfig.from_dict({}))
        self.assertTrue(blocking_failed(results))
        self.assertEqual(gate_summary(results)["blocking_failed"], 3)

    def test_warnings_do_not_block(self):
        metrics = copy.deepcopy(HEALTHY)
        metrics["background_share"]["val"]["in_range"] = False
        metrics["sufficiency"]["arma_de_fuego"]["gap_images"] = 10
        metrics["boxes"]["tiny"]["pct"] = 50.0
        metrics["process"]["flags"]["calibrated"] = False
        metrics["process"]["anonymization"]["done"] = False
        metrics["onp_weapon_overlap"].update(pairs=1, frames=1,
                                             per_split={"train": 1, "val": 0, "test": 0})
        result = statuses(metrics)
        for gate in ("background_share", "sufficiency", "tiny_boxes", "flags_calibrated",
                     "anonymization", "onp_weapon_overlap"):
            self.assertEqual(result[gate], "warn", gate)
        results = evaluate_gates(metrics, QualityConfig.from_dict({}))
        self.assertFalse(blocking_failed(results))
        self.assertEqual(gate_summary(results),
                         {"total": 9, "passed": 3, "warnings": 6, "blocking_failed": 0})

    def test_unknown_flag_calibration_warns(self):
        metrics = copy.deepcopy(HEALTHY)
        metrics["process"]["flags"]["calibrated"] = None
        self.assertEqual(statuses(metrics)["flags_calibrated"], "warn")

    def test_threshold_and_severity_come_from_config(self):
        metrics = copy.deepcopy(HEALTHY)
        metrics["integrity"]["total_errors"] = 3
        config = QualityConfig.from_dict({"gates": [
            {"id": "integrity", "description": "d", "severity": "blocking", "max_errors": 3},
            {"id": "tiny_boxes", "description": "d", "severity": "blocking", "max_pct": 1.0}]})
        metrics["boxes"]["tiny"]["pct"] = 2.0
        results = {r.id: r for r in evaluate_gates(metrics, config)}
        self.assertEqual(results["integrity"].status, "pass")
        self.assertEqual(results["tiny_boxes"].status, "fail")
        self.assertIn("2.0", results["tiny_boxes"].detail)

    def test_no_classes_with_boxes(self):
        metrics = copy.deepcopy(HEALTHY)
        metrics["sufficiency"] = {}
        metrics["boxes"] = {"count": 0, "tiny": {"count": 0, "pct": None}}
        result = statuses(metrics)
        self.assertEqual(result["class_in_every_split"], "fail")
        self.assertEqual(result["sufficiency"], "warn")
        self.assertEqual(result["tiny_boxes"], "pass")


if __name__ == "__main__":
    unittest.main()
