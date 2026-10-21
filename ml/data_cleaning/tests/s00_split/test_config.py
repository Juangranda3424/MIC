"""Domain tests: parsing and validation of the split config."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s00_split.domain.config import FrozenVideo, SplitConfig
from ml.data_cleaning.s00_split.domain.errors import SplitError

from .helpers import GROUPS


class SplitConfigTest(unittest.TestCase):
    def test_round_trip(self):
        data = {
            "group_key": "location_id", "groups": GROUPS,
            "frozen_test": {"videos": [{"video_id": "a", "sha256": "h"}]},
        }
        cfg = SplitConfig.from_dict(data)
        self.assertEqual(cfg.frozen_test, (FrozenVideo("a", "h"),))
        self.assertEqual(cfg.split_of_group()["P3"], "train")
        self.assertEqual(SplitConfig.from_dict(cfg.to_dict()), cfg)

    def test_not_frozen_by_default(self):
        cfg = SplitConfig.from_dict({"group_key": "location_id", "groups": GROUPS})
        self.assertIsNone(cfg.frozen_test)
        self.assertIsNone(cfg.to_dict()["frozen_test"])

    def test_group_in_two_splits_fails(self):
        groups = {"train": ["P1", "P2"], "val": ["P4"], "test": ["P2"]}
        with self.assertRaisesRegex(SplitError, "P2.*train.*test"):
            SplitConfig.from_dict({"group_key": "location_id", "groups": groups})

    def test_missing_or_unknown_split_fails(self):
        with self.assertRaisesRegex(SplitError, "splits"):
            SplitConfig.from_dict({"group_key": "location_id", "groups": {"train": ["P1"]}})
        with self.assertRaisesRegex(SplitError, "splits"):
            SplitConfig.from_dict(
                {"group_key": "location_id", "groups": {**GROUPS, "holdout": ["P9"]}}
            )

    def test_missing_group_key_fails(self):
        with self.assertRaisesRegex(SplitError, "group_key"):
            SplitConfig.from_dict({"groups": GROUPS})


if __name__ == "__main__":
    unittest.main()
