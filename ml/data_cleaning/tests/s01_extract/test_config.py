"""Domain tests: parsing and validation of the extract config."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from ml.data_cleaning.s01_extract.domain.config import ExtractConfig
from ml.data_cleaning.s01_extract.domain.errors import ExtractError

CONFIG_PATH = Path(__file__).resolve().parents[2] / "s01_extract" / "config" / "extract_config.json"

DEFAULT_DICT = {
    "fps": 2.0, "jpeg_quality": 2, "saturation_value": 250,
    "discard": {"black_max_luma": 8.0, "frozen_max_diff": 0.0},
    "flags": {"min_sharpness": None, "min_luma": None, "max_saturated_pct": None},
}


def with_changes(**changes) -> dict:
    """Return a deep copy of DEFAULT_DICT; keys like ``flags.min_luma`` reach nested sections."""
    data = json.loads(json.dumps(DEFAULT_DICT))
    for dotted, value in changes.items():
        *parents, key = dotted.split(".")
        target = data
        for part in parents:
            target = target[part]
        target[key] = value
    return data


class ExtractConfigTest(unittest.TestCase):
    def test_defaults(self):
        cfg = ExtractConfig()
        self.assertEqual((cfg.fps, cfg.jpeg_quality, cfg.saturation_value), (2.0, 2, 250))
        self.assertEqual((cfg.black_max_luma, cfg.frozen_max_diff), (8.0, 0.0))
        self.assertIsNone(cfg.min_sharpness)
        self.assertIsNone(cfg.min_luma)
        self.assertIsNone(cfg.max_saturated_pct)

    def test_to_dict_matches_json_layout(self):
        self.assertEqual(ExtractConfig().to_dict(), DEFAULT_DICT)

    def test_round_trip_with_calibrated_flags(self):
        data = with_changes(**{"flags.min_sharpness": 35.5, "flags.min_luma": 20,
                               "flags.max_saturated_pct": 15.0})
        cfg = ExtractConfig.from_dict(data)
        self.assertEqual(cfg.min_luma, 20.0)
        self.assertIsInstance(cfg.min_luma, float)
        self.assertEqual(ExtractConfig.from_dict(cfg.to_dict()), cfg)

    def test_committed_json_loads_into_defaults(self):
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        self.assertEqual(ExtractConfig.from_dict(data), ExtractConfig())

    def test_missing_keys_take_defaults(self):
        self.assertEqual(ExtractConfig.from_dict({}), ExtractConfig())
        self.assertEqual(ExtractConfig.from_dict({"fps": 5}).fps, 5.0)

    def test_errors_are_value_errors(self):
        self.assertTrue(issubclass(ExtractError, ValueError))

    def test_unknown_keys_fail(self):
        for data in ({**DEFAULT_DICT, "fsp": 2}, with_changes(**{"discard.blur": 1}),
                     with_changes(**{"flags.max_luma": 1})):
            with self.subTest(data=data), self.assertRaisesRegex(ExtractError, "unknown"):
                ExtractConfig.from_dict(data)

    def test_sections_must_be_objects(self):
        with self.assertRaisesRegex(ExtractError, "discard"):
            ExtractConfig.from_dict(with_changes(discard=[1, 2]))

    def test_wrong_types_fail(self):
        cases = {
            "fps": "2", "jpeg_quality": 2.5, "saturation_value": True,
            "discard.black_max_luma": None, "flags.min_luma": False, "flags.min_sharpness": "10",
        }
        for key, value in cases.items():
            with self.subTest(key=key), self.assertRaisesRegex(ExtractError, key.split(".")[-1]):
                ExtractConfig.from_dict(with_changes(**{key: value}))

    def test_out_of_range_values_fail(self):
        cases = {
            "fps": 0, "jpeg_quality": 1, "saturation_value": 256,
            "discard.black_max_luma": -1, "discard.frozen_max_diff": -0.1,
            "flags.min_sharpness": -1, "flags.min_luma": -5, "flags.max_saturated_pct": 100.5,
        }
        for key, value in cases.items():
            with self.subTest(key=key), self.assertRaisesRegex(ExtractError, key.split(".")[-1]):
                ExtractConfig.from_dict(with_changes(**{key: value}))
        with self.assertRaisesRegex(ExtractError, "jpeg_quality"):
            ExtractConfig.from_dict(with_changes(jpeg_quality=32))
        with self.assertRaisesRegex(ExtractError, "saturation_value"):
            ExtractConfig.from_dict(with_changes(saturation_value=0))

    def test_constructor_validates_too(self):
        with self.assertRaisesRegex(ExtractError, "fps"):
            ExtractConfig(fps=-1.0)

    def test_config_is_immutable(self):
        with self.assertRaises(AttributeError):
            ExtractConfig().fps = 3.0  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
