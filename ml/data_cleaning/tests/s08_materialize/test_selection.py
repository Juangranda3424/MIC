"""Tests for frame selection: status, redundancy selection, label states, joins."""

from __future__ import annotations

import tempfile
import unittest
from collections import Counter
from pathlib import Path

from ml.data_cleaning.s08_materialize.domain.errors import MaterializeError
from ml.data_cleaning.s08_materialize.domain.selection import Box, select_frames

from .helpers import Dataset, box_row


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Dataset(Path(self._tmp.name))

    def select(self, redundancy: bool = True, group_keys=("video_id", "location_id",
                                                          "subject_id", "camera_id")):
        d = self.data
        return select_frames(d.index_rows, d.label_rows, d.box_rows, d.assignment_rows,
                             d.manifest_rows, d.redundancy_rows if redundancy else None,
                             group_keys)

    def label(self, frame_id: str) -> dict:
        return next(r for r in self.data.label_rows if r["frame_id"] == frame_id)

    def test_all_kept_frames_selected_with_boxes_and_groups(self):
        selection = self.select()
        self.assertEqual(selection.errors, [])
        self.assertEqual(len(selection.frames), 12)
        first = selection.frames[0]
        self.assertEqual(first.frame_id, "G_train_f00000")
        self.assertEqual(first.split, "train")
        self.assertEqual((first.width, first.height), (64, 48))
        self.assertEqual(first.boxes, (Box("arma_de_fuego", 8.0, 12.0, 32.0, 24.0),))
        self.assertEqual(first.groups, {"video_id": "G_train", "location_id": "P1",
                                        "subject_id": "V1", "camera_id": "C1"})
        self.assertEqual(Counter(f.label_state for f in selection.frames),
                         {"positive": 6, "negative": 6})

    def test_discarded_frames_are_skipped(self):
        self.data.index_rows[0]["status"] = "discarded"
        selection = self.select()
        self.assertEqual(len(selection.frames), 11)
        self.assertEqual(selection.skipped["not_kept"], 1)

    def test_redundancy_selected_false_is_skipped_only_when_given(self):
        self.data.redundancy_rows[1]["selected"] = "false"
        self.assertEqual(len(self.select().frames), 11)
        self.assertEqual(self.select().skipped["not_selected"], 1)
        self.assertEqual(len(self.select(redundancy=False).frames), 12)

    def test_kept_frame_missing_from_redundancy_is_an_error(self):
        del self.data.redundancy_rows[0]
        self.assertEqual(self.select().errors, [("G_train_f00000", "missing_in_redundancy")])

    def test_empty_state_is_valid(self):
        row = self.label("G_train_f00001")
        row["label_state"], row["box_count"] = "empty", "0"
        self.data.box_rows = [b for b in self.data.box_rows if b["frame_id"] != "G_train_f00001"]
        selection = self.select()
        self.assertEqual(selection.errors, [])
        frame = next(f for f in selection.frames if f.frame_id == "G_train_f00001")
        self.assertEqual((frame.label_state, frame.boxes), ("empty", ()))

    def test_blocking_label_states_are_listed(self):
        self.label("N_val_f00000")["label_state"] = "unlabeled"
        self.label("N_val_f00001")["label_state"] = "missing_in_labels"
        self.label("N_test_f00000")["label_state"] = "weird"
        self.data.label_rows = [r for r in self.data.label_rows
                                if r["frame_id"] != "N_test_f00001"]
        self.assertEqual(sorted(self.select().errors), [
            ("N_test_f00000", "invalid_label_state"),
            ("N_test_f00001", "absent_from_labels"),
            ("N_val_f00000", "unlabeled"),
            ("N_val_f00001", "missing_in_labels"),
        ])

    def test_unlabeled_but_not_selected_is_not_an_error(self):
        self.label("N_val_f00000")["label_state"] = "unlabeled"
        next(r for r in self.data.redundancy_rows
             if r["frame_id"] == "N_val_f00000")["selected"] = "false"
        self.assertEqual(self.select().errors, [])

    def test_box_consistency_errors(self):
        self.data.box_rows.append(box_row("N_train_f00000", "N_train", "train"))
        self.data.box_rows = [b for b in self.data.box_rows if b["frame_id"] != "G_val_f00000"]
        self.data.box_rows.append(box_row("G_val_f00000", "G_val", "val", class_name="pistola"))
        self.assertEqual(sorted(self.select().errors), [
            ("G_val_f00000", "unknown_class"),
            ("N_train_f00000", "box_count_mismatch"),
        ])

    def test_split_must_match_assignment(self):
        self.data.index_rows[0]["split"] = "val"
        self.data.assignment_rows = [r for r in self.data.assignment_rows
                                     if r["video_id"] != "N_test"]
        errors = self.select().errors
        self.assertIn(("G_train_f00000", "split_mismatch"), errors)
        self.assertIn(("N_test_f00000", "not_in_assignment"), errors)

    def test_unknown_group_key_raises(self):
        with self.assertRaises(MaterializeError):
            self.select(group_keys=("video_id", "weather"))


if __name__ == "__main__":
    unittest.main()
