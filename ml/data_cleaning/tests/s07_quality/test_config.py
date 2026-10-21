"""Config validation tests: defaults, shipped file, strict rules."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from ml.data_cleaning.s07_quality.domain.config import GATE_IDS, QualityConfig
from ml.data_cleaning.s07_quality.domain.errors import QualityError

SHIPPED = Path(__file__).resolve().parents[2] / "s07_quality/config/quality_gates.json"


class ConfigTest(unittest.TestCase):
    def test_defaults(self):
        config = QualityConfig.from_dict({})
        self.assertEqual(config.min_images_per_class, 1500)
        self.assertEqual(config.min_instances_per_class, 10000)
        self.assertEqual((config.background_min_pct, config.background_max_pct), (0.0, 10.0))
        self.assertEqual((config.tiny_min_side_px, config.tiny_imgsz), (32, 640))
        self.assertEqual([g.id for g in config.gates], list(GATE_IDS))
        severities = {g.id: g.severity for g in config.gates}
        self.assertEqual({k for k, v in severities.items() if v == "blocking"},
                         {"integrity", "class_in_every_split", "no_empty_split"})

    def test_shipped_file_equals_defaults_and_round_trips(self):
        data = json.loads(SHIPPED.read_text(encoding="utf-8"))
        config = QualityConfig.from_dict(data)
        self.assertEqual(config, QualityConfig.from_dict({}))
        self.assertEqual(QualityConfig.from_dict(config.to_dict()), config)

    def test_gate_list_may_omit_gates(self):
        config = QualityConfig.from_dict({"gates": [
            {"id": "integrity", "description": "x", "severity": "warning", "max_errors": 5}]})
        self.assertEqual(len(config.gates), 1)
        self.assertEqual(config.gates[0].params, {"max_errors": 5})

    def test_invalid_configs(self):
        bad = [
            [],
            {"unknown": 1},
            {"sufficiency": {"min_images_per_class": -1}},
            {"sufficiency": {"min_images_per_class": True}},
            {"sufficiency": {"other": 1}},
            {"background_share": {"min_pct": 20, "max_pct": 10}},
            {"background_share": {"max_pct": 120}},
            {"tiny_box": {"min_side_px": 0}},
            {"tiny_box": {"imgsz": 1.5}},
            {"tiny_box": {"max_relative_area": 2}},
            {"edge_density": {"gradient_threshold": -1}},
            {"edge_density": {"max_side": 4}},
            {"gates": {}},
            {"gates": [{"id": "nope", "description": "x", "severity": "warning"}]},
            {"gates": [{"id": "integrity", "description": "x", "severity": "fatal"}]},
            {"gates": [{"id": "integrity", "description": "", "severity": "warning"}]},
            {"gates": [{"id": "integrity", "severity": "warning"}]},
            {"gates": [{"id": "integrity", "description": "x", "severity": "warning",
                        "max_pct": 3}]},
            {"gates": [{"id": "tiny_boxes", "description": "x", "severity": "warning",
                        "max_pct": 101}]},
            {"gates": [{"id": "integrity", "description": "x", "severity": "blocking"},
                       {"id": "integrity", "description": "y", "severity": "blocking"}]},
        ]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(QualityError):
                QualityConfig.from_dict(data)


if __name__ == "__main__":
    unittest.main()
