"""Tests for the pre-annotation config (strict JSON, shipped default)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.s05a_preannotate.adapters.json_config import load_config
from ml.data_cleaning.s05a_preannotate.cli import DEFAULT_CONFIG
from ml.data_cleaning.s05a_preannotate.domain.config import PreannotateConfig


def valid() -> dict:
    return {"confidence": 0.25, "imgsz": 640, "device": None,
            "detectors": {"coco": {"weights": "yolo26l.pt"},
                          "yoloe": {"weights": "yoloe-26l-seg.pt"}}}


class ConfigTest(unittest.TestCase):
    def test_shipped_default_loads(self):
        config = load_config(DEFAULT_CONFIG)
        self.assertEqual(config.detector_names, ("coco", "yoloe"))

    def test_from_dict(self):
        config = PreannotateConfig.from_dict(valid())
        self.assertEqual((config.confidence, config.imgsz, config.device), (0.25, 640, None))
        self.assertEqual(config.weights, {"coco": "yolo26l.pt", "yoloe": "yoloe-26l-seg.pt"})

    def test_one_detector_is_enough(self):
        data = valid()
        del data["detectors"]["coco"]
        self.assertEqual(PreannotateConfig.from_dict(data).detector_names, ("yoloe",))

    def test_invalid_values(self):
        cases = {
            "confidence 0": {"confidence": 0},
            "confidence 1": {"confidence": 1},
            "confidence bool": {"confidence": True},
            "imgsz": {"imgsz": 0},
            "device": {"device": 3},
            "no detectors": {"detectors": {}},
            "unknown detector": {"detectors": {"sam3": {"weights": "x.pt"}}},
            "empty weights": {"detectors": {"coco": {"weights": " "}}},
            "extra detector key": {"detectors": {"coco": {"weights": "a.pt", "conf": 1}}},
            "unknown key": {"batch": 4},
        }
        for name, change in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                PreannotateConfig.from_dict({**valid(), **change})

    def test_missing_key(self):
        data = valid()
        del data["imgsz"]
        with self.assertRaises(ValueError):
            PreannotateConfig.from_dict(data)

    def test_load_reports_bad_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text("{")
            with self.assertRaises(ValueError):
                load_config(path)
            path.write_text(json.dumps(valid()))
            self.assertEqual(load_config(path).imgsz, 640)


if __name__ == "__main__":
    unittest.main()
