"""Tests for the materialize config model."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from ml.data_cleaning.s08_materialize.domain.config import MaterializeConfig
from ml.data_cleaning.s08_materialize.domain.errors import MaterializeError

SHIPPED = (Path(__file__).resolve().parents[2] / "s08_materialize/config/materialize_config.json")


class ConfigTest(unittest.TestCase):
    def test_defaults(self):
        config = MaterializeConfig()
        self.assertEqual(config.blocking_group_keys, ("video_id", "location_id"))
        self.assertEqual(config.warning_group_keys, ("subject_id", "camera_id"))
        self.assertEqual(config.near_duplicate_max_hamming, 4)
        self.assertEqual(config.near_duplicate_sample, 50)

    def test_shipped_config_equals_defaults(self):
        data = json.loads(SHIPPED.read_text(encoding="utf-8"))
        self.assertEqual(MaterializeConfig.from_dict(data), MaterializeConfig())
        self.assertEqual(MaterializeConfig().to_dict(), data)

    def test_round_trip(self):
        config = MaterializeConfig.from_dict({"warning_group_keys": ["subject_id"],
                                              "near_duplicate_max_hamming": 6})
        self.assertEqual(MaterializeConfig.from_dict(config.to_dict()), config)

    def test_require_class_coverage_defaults_to_true_and_is_not_serialized(self):
        config = MaterializeConfig.from_dict({})
        self.assertTrue(config.require_class_coverage)
        self.assertNotIn("require_class_coverage", config.to_dict())

    def test_require_class_coverage_false_round_trips(self):
        config = MaterializeConfig.from_dict({"require_class_coverage": False})
        self.assertFalse(config.require_class_coverage)
        self.assertIs(config.to_dict()["require_class_coverage"], False)
        self.assertEqual(MaterializeConfig.from_dict(config.to_dict()), config)

    def test_require_class_coverage_must_be_a_bool(self):
        for bad in ("false", 0, 1, None):
            with self.subTest(bad=bad), self.assertRaisesRegex(
                    MaterializeError, "require_class_coverage.*true or false"):
                MaterializeConfig.from_dict({"require_class_coverage": bad})

    def test_invalid(self):
        cases = [
            [],
            {"unknown": 1},
            {"blocking_group_keys": "video_id"},
            {"blocking_group_keys": ["location_id"]},  # video_id must block
            {"blocking_group_keys": ["video_id", ""]},
            {"warning_group_keys": ["video_id"]},  # overlap with blocking
            {"near_duplicate_max_hamming": 65},
            {"near_duplicate_max_hamming": True},
            {"near_duplicate_sample": -1},
            {"seed": 1.5},
        ]
        for data in cases:
            with self.subTest(data=data), self.assertRaises(MaterializeError):
                MaterializeConfig.from_dict(data)


if __name__ == "__main__":
    unittest.main()
