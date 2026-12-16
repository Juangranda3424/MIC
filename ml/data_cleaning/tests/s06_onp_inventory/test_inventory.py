"""Domain tests: counts per object x split x dataset, gaps below the minimum, invalid inputs."""

from __future__ import annotations

import unittest

from ml.data_cleaning.common.onp_objects import ONP_OBJECTS
from ml.data_cleaning.s06_onp_inventory.domain.errors import InventoryError
from ml.data_cleaning.s06_onp_inventory.domain.inventory import (
    DEFAULT_MINIMUMS, GAP_COLUMNS, INVENTORY_COLUMNS, SPLITS, DatasetLabels, build_inventory,
)

from .helpers import box_row, frame_row

OBJECT_KEYS = [o.key for o in ONP_OBJECTS]


def uclm() -> DatasetLabels:
    """train: celular x2 on two frames of v1, llaves x1 on v1; val: celular x1 on v2.

    A native weapon box and an unlabeled frame are present and must be ignored.
    """
    frames = [frame_row("v1_f0", "v1", "train"), frame_row("v1_f1", "v1", "train"),
              frame_row("v2_f0", "v2", "val"),
              frame_row("v3_f0", "v3", "test", label_state="unlabeled", box_count=0),
              frame_row("v4_f0", "v4", "test", label_state="negative", box_count=0,
                        category="sin_objeto")]
    boxes = [box_row("v1_f0", "celular"), box_row("v1_f1", "celular"),
             box_row("v1_f1", "llaves"), box_row("v2_f0", "celular", "v2", "val"),
             box_row("v1_f0", "Handgun", box_source="native", class_name="arma_de_fuego",
                     box_id="native_1")]
    return DatasetLabels("uclm", frames, boxes)


def own() -> DatasetLabels:
    """train: celular x1 on w1 and llaves x1 on w2; test: celular x1 on w3."""
    frames = [frame_row("w1_f0", "w1", "train"), frame_row("w2_f0", "w2", "train"),
              frame_row("w3_f0", "w3", "test")]
    boxes = [box_row("w1_f0", "celular", "w1"), box_row("w2_f0", "llaves", "w2"),
             box_row("w3_f0", "celular", "w3", "test")]
    return DatasetLabels("own", frames, boxes)


class BuildInventoryTest(unittest.TestCase):
    def test_lists_every_object_split_and_dataset_with_zeros(self):
        result = build_inventory([uclm(), own()], DEFAULT_MINIMUMS)
        self.assertEqual(len(result.rows), 14 * 3 * 2)
        self.assertEqual(list(result.rows[0]), INVENTORY_COLUMNS)
        self.assertEqual([r["object"] for r in result.rows[:6]], ["celular"] * 6)
        self.assertEqual([(r["split"], r["dataset"]) for r in result.rows[:6]],
                         [("train", "uclm"), ("train", "own"), ("val", "uclm"), ("val", "own"),
                          ("test", "uclm"), ("test", "own")])
        self.assertEqual([r["object"] for r in result.rows[::6]], OBJECT_KEYS)
        zero = [r for r in result.rows if r["object"] == "tripode"]
        self.assertTrue(all((r["instances"], r["frames"], r["videos"]) == (0, 0, 0) for r in zero))

    def test_counts_instances_distinct_frames_and_videos_per_cell(self):
        rows = {(r["object"], r["split"], r["dataset"]): r
                for r in build_inventory([uclm(), own()], DEFAULT_MINIMUMS).rows}
        celular = rows[("celular", "train", "uclm")]
        self.assertEqual((celular["instances"], celular["frames"], celular["videos"]), (2, 2, 1))
        self.assertEqual((celular["confused_with"], celular["detector"]), ("arma_corta", "coco"))
        llaves = rows[("llaves", "train", "uclm")]
        self.assertEqual((llaves["instances"], llaves["frames"], llaves["videos"]), (1, 1, 1))
        self.assertEqual(rows[("celular", "val", "uclm")]["instances"], 1)
        self.assertEqual(rows[("celular", "test", "own")]["instances"], 1)
        self.assertEqual(rows[("celular", "test", "uclm")]["instances"], 0)

    def test_gaps_sum_datasets_and_list_only_cells_below_minimum(self):
        minimums = {"train": 3, "val": 1, "test": 1}
        result = build_inventory([uclm(), own()], minimums)
        self.assertEqual(list(result.gaps[0]), GAP_COLUMNS)
        by_key = {(g["object"], g["split"]): g for g in result.gaps}
        # celular: train 3 (2 + 1) reaches the minimum; val 1 and test 1 reach it: no gap.
        self.assertNotIn(("celular", "train"), by_key)
        self.assertNotIn(("celular", "val"), by_key)
        self.assertNotIn(("celular", "test"), by_key)
        llaves = by_key[("llaves", "train")]
        self.assertEqual((llaves["instances"], llaves["minimum"], llaves["missing"]), (2, 3, 1))
        self.assertEqual(llaves["datasets"], "uclm=1;own=1")
        self.assertEqual(by_key[("llaves", "val")]["missing"], 1)
        # 14 objects x 3 splits = 42 cells, 3 covered by celular; catalog order, then split.
        self.assertEqual(len(result.gaps), 39)
        self.assertEqual([g["object"] for g in result.gaps[:3]], ["billetera"] * 3)
        self.assertEqual([g["split"] for g in result.gaps[:3]], list(SPLITS))

    def test_zero_minimum_never_reports_a_gap(self):
        result = build_inventory([uclm()], {"train": 0, "val": 0, "test": 0})
        self.assertEqual(result.gaps, [])

    def test_totals_count_onp_instances_and_reviewed_frames(self):
        totals = build_inventory([uclm(), own()], DEFAULT_MINIMUMS).totals
        self.assertEqual(totals["datasets"], ["uclm", "own"])
        self.assertEqual(totals["onp_instances"], {"train": 5, "val": 1, "test": 1})
        self.assertEqual(totals["onp_instances_by_dataset"]["uclm"],
                         {"train": 3, "val": 1, "test": 0})
        # reviewed = label_state other than unlabeled / missing_in_labels.
        self.assertEqual(totals["reviewed_frames"]["uclm"], {"train": 2, "val": 1, "test": 1})
        self.assertEqual(totals["reviewed_frames"]["own"], {"train": 2, "val": 0, "test": 1})
        self.assertEqual(totals["minimums"], DEFAULT_MINIMUMS)
        self.assertEqual(totals["cells_below_minimum"], 42)

    def test_excluded_frames_are_not_reviewed_frames(self):
        dataset = DatasetLabels("uclm", [frame_row("f1"),
                                         frame_row("f2", label_state="excluded", box_count=0)], [])
        result = build_inventory([dataset], dict(DEFAULT_MINIMUMS))
        self.assertEqual(result.totals["reviewed_frames"]["uclm"]["train"], 1)

    def test_default_minimums(self):
        self.assertEqual(DEFAULT_MINIMUMS, {"train": 30, "val": 10, "test": 10})

    def test_rejects_unknown_object_key(self):
        bad = DatasetLabels("x", [frame_row("f0")], [box_row("f0", "pistola")])
        with self.assertRaisesRegex(InventoryError, r"x: boxes\.csv.*original_class 'pistola'"):
            build_inventory([bad], DEFAULT_MINIMUMS)

    def test_rejects_unknown_split_and_box_source(self):
        bad_split = DatasetLabels("x", [frame_row("f0")], [box_row("f0", "celular", split="dev")])
        with self.assertRaisesRegex(InventoryError, r"split 'dev'"):
            build_inventory([bad_split], DEFAULT_MINIMUMS)
        bad_source = DatasetLabels("x", [frame_row("f0")],
                                   [box_row("f0", "celular", box_source="model")])
        with self.assertRaisesRegex(InventoryError, r"box_source 'model'"):
            build_inventory([bad_source], DEFAULT_MINIMUMS)

    def test_rejects_duplicate_dataset_names_and_bad_minimums(self):
        with self.assertRaisesRegex(InventoryError, "duplicated dataset name 'uclm'"):
            build_inventory([uclm(), uclm()], DEFAULT_MINIMUMS)
        with self.assertRaisesRegex(InventoryError, "no dataset"):
            build_inventory([], DEFAULT_MINIMUMS)
        with self.assertRaisesRegex(InventoryError, "minimum for val"):
            build_inventory([uclm()], {"train": 1, "val": -1, "test": 1})
        with self.assertRaisesRegex(InventoryError, "minimums must name train, val, test"):
            build_inventory([uclm()], {"train": 1})


if __name__ == "__main__":
    unittest.main()
