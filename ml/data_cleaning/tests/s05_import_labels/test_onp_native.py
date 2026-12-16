"""Native boxes of non-dangerous objects (profile ``onp_native_labels``): never imported by s05."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ml.data_cleaning.common.profile import DatasetProfile, load_profile
from ml.data_cleaning.s05_import_labels.adapters.voc_reader import find_voc_files, read_voc
from ml.data_cleaning.s05_import_labels.application.import_labels import (
    build_meta, import_labels, summary_lines,
)
from ml.data_cleaning.s05_import_labels.application.native_onp import native_onp_boxes

from .helpers import index_row, onp_review, voc_xml
from .test_voc_import import FULL_HD, SEG_A, frames_manifest_row, hd_row


def native_profile(**changes) -> DatasetProfile:
    """``mock_attack`` with ``smartphone`` and ``billete`` as native ONP labels."""
    data = load_profile("mock_attack").to_dict()
    data["onp_native_labels"] = {"smartphone": "celular", "billete": "billete"}
    data.update(changes)
    return DatasetProfile.from_dict(data)


class NativeOnpImportTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name)
        self.write(1, [("Handgun", (100, 100, 130, 150)), ("smartphone", (5, 5, 50, 50))])
        self.write(2, [("billete", (5, 5, 50, 50))])
        self.manifest = [frames_manifest_row(SEG_A)]
        self.index = [hd_row(SEG_A, 1), hd_row(SEG_A, 2)]

    def write(self, n: int, objects) -> None:
        (self.raw / f"{SEG_A}_frame_{n}.xml").write_text(voc_xml(FULL_HD, objects))

    def run_import(self, profile, review=True):
        onp = onp_review(self.index, {f"{SEG_A}_f00002": [("billete", [7, 7, 40, 40],
                                                           FULL_HD)]}) if review else None
        return import_labels(self.index, self.manifest, self.raw, profile, read_voc,
                             find_voc_files, onp=onp)

    def test_native_onp_boxes_are_skipped_not_errors_not_boxes(self):
        result = self.run_import(native_profile())
        self.assertEqual(result.errors, [])
        self.assertEqual(result.skipped_onp_native, Counter({"smartphone": 1, "billete": 1}))
        self.assertEqual([(b["frame_id"], b["class_name"], b["box_source"],
                           b["original_class"]) for b in result.boxes],
                         [(f"{SEG_A}_f00001", "arma_de_fuego", "native", "Handgun"),
                          (f"{SEG_A}_f00002", "objeto_no_peligroso", "onp_review", "billete")])

    def test_frame_state_still_follows_the_onp_review(self):
        states = {r["frame_id"]: r["label_state"]
                  for r in self.run_import(native_profile()).frames}
        self.assertEqual(states, {f"{SEG_A}_f00001": "positive", f"{SEG_A}_f00002": "positive"})
        states = {r["frame_id"]: (r["label_state"], r["box_count"])
                  for r in self.run_import(native_profile(), review=False).frames}
        self.assertEqual(states, {f"{SEG_A}_f00001": ("unlabeled", "1"),
                                  f"{SEG_A}_f00002": ("unlabeled", "0")})

    def test_summary_and_meta_count_the_skipped_boxes(self):
        profile = native_profile()
        result = self.run_import(profile)
        meta = build_meta(result, profile, "v1", "2026-12-16T00:00:00Z")
        self.assertEqual(meta["boxes"]["skipped_onp_native"],
                         {"billete": 1, "smartphone": 1})
        self.assertTrue(any(line.startswith("skipped native onp boxes: 2")
                            for line in summary_lines(result)))

    def test_without_the_key_an_unmapped_class_is_still_an_error(self):
        profile = load_profile("mock_attack")
        result = self.run_import(profile)
        self.assertEqual(len(result.errors), 2)
        self.assertIn("'smartphone'", result.errors[0])
        meta = build_meta(result, profile, "v1", "2026-12-16T00:00:00Z")
        self.assertNotIn("skipped_onp_native", meta["boxes"])
        self.assertFalse(any("skipped" in line for line in summary_lines(result)))


class NativeOnpBoxesTest(unittest.TestCase):
    """``native_onp_boxes``: the boxes s05a turns into proposals."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.raw = Path(tmp.name)
        self.manifest = [frames_manifest_row(SEG_A)]

    def write(self, n: int, objects, size=FULL_HD) -> None:
        (self.raw / f"{SEG_A}_frame_{n}.xml").write_text(voc_xml(size, objects))

    def boxes(self, index, profile=None):
        return native_onp_boxes(index, self.manifest, self.raw, profile or native_profile(),
                                read_voc, find_voc_files)

    def test_boxes_of_mapped_classes_in_frame_pixels(self):
        self.write(1, [("Handgun", (1, 1, 9, 9)), ("smartphone", (10, 20, 50, 60))])
        found = self.boxes([hd_row(SEG_A, 1)])
        self.assertEqual(found.missing_files, 0)
        (box,) = found.boxes[f"{SEG_A}_f00001"]
        self.assertEqual((box.object_key, box.raw_class), ("celular", "smartphone"))
        self.assertEqual((box.x, box.y, box.width, box.height), (10, 20, 40, 40))

    def test_scaled_from_the_declared_size_and_clipped(self):
        self.write(1, [("billete", (900, 500, 1100, 700))], size=(1000, 600))
        row = index_row(SEG_A, 1, width=500, height=300)
        (box,) = self.boxes([row]).boxes[f"{SEG_A}_f00001"]
        self.assertEqual((box.x, box.y, box.width, box.height), (450, 250, 50, 50))

    def test_missing_xml_is_counted_and_gives_no_boxes(self):
        found = self.boxes([hd_row(SEG_A, 7)])
        self.assertEqual((found.boxes, found.missing_files), ({}, 1))

    def test_frame_with_an_excluded_box_gives_none(self):
        self.write(1, [("Short_rifle", (1, 1, 9, 9)), ("smartphone", (10, 20, 50, 60))])
        self.assertEqual(self.boxes([hd_row(SEG_A, 1)]).boxes, {})

    def test_skips_frames_that_are_not_kept_and_profiles_without_the_key(self):
        self.write(1, [("smartphone", (10, 20, 50, 60))])
        self.assertEqual(self.boxes([index_row(SEG_A, 1, status="dropped", width=1920,
                                               height=1080)]).boxes, {})
        self.assertEqual(self.boxes([hd_row(SEG_A, 1)], load_profile("mock_attack")).boxes, {})
