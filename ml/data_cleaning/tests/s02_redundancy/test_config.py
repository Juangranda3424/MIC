"""Domain tests: parsing and validation of the redundancy config."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from ml.data_cleaning.s02_redundancy.domain.config import RedundancyConfig
from ml.data_cleaning.s02_redundancy.domain.errors import RedundancyError

CONFIG_PATH = (Path(__file__).resolve().parents[2] / "s02_redundancy" / "config"
               / "redundancy_config.json")
DEFAULT_DICT = {"max_hamming": 4, "max_mse": 25.0, "thumb_size": 128, "apply": False}


class RedundancyConfigTest(unittest.TestCase):
    def test_committed_config_holds_the_defaults(self):
        data = json.loads(CONFIG_PATH.read_text())
        self.assertEqual(data, DEFAULT_DICT)
        self.assertEqual(RedundancyConfig.from_dict(data), RedundancyConfig())

    def test_round_trip(self):
        config = RedundancyConfig.from_dict({"max_hamming": 6, "max_mse": 10, "thumb_size": 64,
                                             "apply": True})
        self.assertEqual(config.max_mse, 10.0)
        self.assertIsInstance(config.max_mse, float)
        self.assertEqual(RedundancyConfig.from_dict(config.to_dict()), config)

    def test_missing_keys_take_defaults(self):
        self.assertEqual(RedundancyConfig.from_dict({}).to_dict(), DEFAULT_DICT)

    def test_invalid_values_are_rejected(self):
        bad = [
            {"max_hamming": -1}, {"max_hamming": 65}, {"max_hamming": 4.0},
            {"max_hamming": True}, {"max_mse": -0.1}, {"max_mse": "25"}, {"max_mse": False},
            {"thumb_size": 7}, {"thumb_size": 1025}, {"thumb_size": 128.0},
            {"apply": 1}, {"apply": "false"}, {"apply": None}, {"unknown": 1},
        ]
        for data in bad:
            with self.subTest(data=data), self.assertRaises(RedundancyError):
                RedundancyConfig.from_dict(data)

    def test_non_object_is_rejected(self):
        with self.assertRaises(RedundancyError):
            RedundancyConfig.from_dict([])


if __name__ == "__main__":
    unittest.main()
