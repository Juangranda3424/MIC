"""Label import tests: excluded videos and frames never become labels or background."""

from __future__ import annotations

import unittest
from pathlib import Path

from ml.data_cleaning.s05_import_labels.application.import_labels import (
    FRAME_COLUMNS, build_meta, import_labels, summary_lines,
)
from ml.data_cleaning.s05_import_labels.domain.labels import LabelBox

from .helpers import (
    FakeReader, document, excluding_profile, index_row, manifest_row, onp_review,
)

ROOT = Path("/raw")
GUN = "PAH1_C1_P1_V1_HB_1"
LONG = "PAH1_C1_P1_V1_HB_2"
NATIVE_BOX = [10, 20, 30, 40]


class ExclusionTest(unittest.TestCase):
    def run_import(self, index, documents, review=True, onp_boxes=None):
        manifest = [manifest_row(GUN), manifest_row(LONG, "Long_Gun", "")]
        self.reader = FakeReader(documents)
        onp = onp_review(index, onp_boxes) if review else None
        return import_labels(index, manifest, ROOT, excluding_profile(), self.reader, onp=onp)

    def mixed_document(self):
        """Frame 1: handgun + long gun. Frame 2: handgun only. Frame 3: no box."""
        doc = document({1: (640, 480), 2: (640, 480), 3: (640, 480)},
                       [(1, NATIVE_BOX), (2, NATIVE_BOX)])
        doc.images[1].boxes.append(LabelBox("9", "Long_Gun", 100, 100, 50, 50))
        return doc

    def states(self, result):
        return {r["frame_id"]: (r["label_state"], r["box_count"], r["exclusion_reason"])
                for r in result.frames}

    def test_frame_with_a_long_firearm_box_is_excluded_entirely(self):
        index = [index_row(GUN, n) for n in range(3)]
        mixed = f"{GUN}_f00000"
        result = self.run_import(index, {GUN: self.mixed_document()}, onp_boxes={
            mixed: [("celular", [1, 1, 20, 20], (640, 480))]})
        self.assertEqual(self.states(result), {
            mixed: ("excluded", "0", "long_firearm"),
            f"{GUN}_f00001": ("positive", "1", ""),
            f"{GUN}_f00002": ("empty", "0", ""),
        })
        self.assertEqual([b["frame_id"] for b in result.boxes], [f"{GUN}_f00001"])
        self.assertEqual(result.errors, [])
        self.assertTrue(all(set(r) == set(FRAME_COLUMNS) for r in result.frames))

    def test_excluded_without_an_onp_review(self):
        result = self.run_import([index_row(GUN, 0)], {GUN: self.mixed_document()}, review=False)
        self.assertEqual(result.frames[0]["label_state"], "excluded")
        self.assertEqual(result.boxes, [])

    def test_long_firearm_box_outside_the_frame_still_excludes(self):
        doc = document({1: (640, 480)}, [(1, [900, 900, 5, 5])], name="Long_Gun")
        result = self.run_import([index_row(GUN, 0)], {GUN: doc})
        self.assertEqual(result.frames[0]["label_state"], "excluded")

    def test_excluded_video_never_becomes_background_even_without_boxes(self):
        # a stale index still holding frames of an excluded video
        index = [index_row(LONG, 0, category="arma_de_fuego"),
                 index_row(LONG, 1, category="sin_objeto")]
        result = self.run_import(index, {LONG: document({1: (640, 480), 2: (640, 480)}, [])},
                                 onp_boxes={index[0]["frame_id"]: [
                                     ("celular", [1, 1, 20, 20], (640, 480))]})
        self.assertEqual([r["label_state"] for r in result.frames], ["excluded", "excluded"])
        self.assertEqual((result.boxes, result.errors), ([], []))
        self.assertEqual(self.reader.calls, [])

    def test_counts_and_reason_in_summary_and_meta(self):
        index = [index_row(GUN, n) for n in range(3)] + [index_row(LONG, 0)]
        result = self.run_import(index, {GUN: self.mixed_document()})
        self.assertIn("excluded: 2 frames in 2 videos (long_firearm 2; labels Long_Gun 2)",
                      summary_lines(result))
        meta = build_meta(result, excluding_profile(), "v1", "2026-11-26T00:00:00Z")
        self.assertEqual(meta["label_states"]["excluded"], 2)
        self.assertEqual(meta["excluded"], {
            "labels": {"Long_Gun": "long_firearm", "Short_rifle": "long_firearm"},
            "frames": 2, "videos": 2, "by_reason": {"long_firearm": 2},
            "by_label": {"Long_Gun": 2}})
        self.assertEqual(meta["classes"], {"arma_de_fuego": 1})


if __name__ == "__main__":
    unittest.main()
