"""Domain tests: IoU, one-to-one matching, sample selection, recall and decision."""

from __future__ import annotations

import unittest

from ml.data_cleaning.common.onp_objects import objects_for_detector
from ml.data_cleaning.s06b_detector_recall.domain.errors import RecallError
from ml.data_cleaning.s06b_detector_recall.domain.recall import (
    RECALL_COLUMNS, RecallInputs, RecallParams, count_matches, iou, measure_recall,
)

from .helpers import frame, proposal, reviewed_box, status

BOX = (100, 100, 50, 50)
FAR = (400, 300, 50, 50)


def inputs(proposals=(), frames=(), boxes=(), statuses=()) -> RecallInputs:
    return RecallInputs(list(proposals), list(frames), list(boxes), list(statuses))


def one_frame(obj: str, instances: list[tuple], proposals: list[dict],
              frame_id: str = "f1") -> RecallInputs:
    return inputs(proposals, [frame(frame_id)],
                  [reviewed_box(frame_id, obj, b) for b in instances],
                  [status(frame_id, n_boxes=len(instances))])


def row_of(result, obj: str) -> dict:
    return next(r for r in result.rows if r["object"] == obj)


class IouTest(unittest.TestCase):
    def test_partial_overlap(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 10, 10)), 50 / 150)

    def test_disjoint_is_zero(self):
        self.assertEqual(iou((0, 0, 10, 10), (20, 20, 5, 5)), 0.0)

    def test_contained_box(self):
        self.assertAlmostEqual(iou((0, 0, 10, 10), (2, 2, 4, 4)), 16 / 100)

    def test_touching_edge_is_zero(self):
        self.assertEqual(iou((0, 0, 10, 10), (10, 0, 10, 10)), 0.0)
        self.assertEqual(iou((0, 0, 10, 10), (0, 10, 10, 10)), 0.0)

    def test_identical_is_one_and_empty_boxes_are_zero(self):
        self.assertEqual(iou((3, 4, 10, 20), (3, 4, 10, 20)), 1.0)
        self.assertEqual(iou((0, 0, 0, 0), (0, 0, 0, 0)), 0.0)


class CountMatchesTest(unittest.TestCase):
    def test_two_proposals_on_one_instance_count_once(self):
        self.assertEqual(count_matches([BOX], [BOX, (101, 101, 50, 50)], 0.5), 1)

    def test_one_proposal_cannot_match_two_instances(self):
        self.assertEqual(count_matches([BOX, (102, 100, 50, 50)], [BOX], 0.5), 1)

    def test_greedy_takes_the_highest_iou_first(self):
        # IoU: a-p0 0.96, b-p0 0.69, b-p1 0.67, a-p1 0.43 (below 0.5): a-p0 first, then b-p1.
        a, b = (0, 0, 100, 100), (20, 0, 100, 100)
        p0, p1 = (2, 0, 100, 100), (40, 0, 100, 100)
        self.assertEqual(count_matches([a, b], [p0, p1], 0.5), 2)

    def test_iou_threshold_is_inclusive(self):
        # IoU exactly 0.5: (0,0,10,10) vs (0,0,10,5) -> 50 / 100.
        self.assertEqual(count_matches([(0, 0, 10, 10)], [(0, 0, 10, 5)], 0.5), 1)
        self.assertEqual(count_matches([(0, 0, 10, 10)], [(0, 0, 10, 4)], 0.5), 0)


class MeasureRecallTest(unittest.TestCase):
    def test_measures_every_catalog_object_of_the_detector_in_catalog_order(self):
        result = measure_recall(inputs(), RecallParams(sample_size=1))
        self.assertEqual([r["object"] for r in result.rows],
                         [o.key for o in objects_for_detector("yoloe")])
        self.assertEqual(list(result.rows[0]), RECALL_COLUMNS)
        coco = measure_recall(inputs(), RecallParams(detector="coco", sample_size=1))
        self.assertEqual([r["object"] for r in coco.rows],
                         [o.key for o in objects_for_detector("coco")])
        self.assertEqual(row_of(coco, "celular")["query"], "cell phone")

    def test_default_parameters(self):
        params = RecallParams()
        self.assertEqual((params.detector, params.sample_size, params.threshold, params.iou),
                         ("yoloe", 50, 0.5, 0.5))

    def test_recall_detected_over_instances(self):
        data = one_frame("escoba", [BOX, FAR], [proposal("f1", "escoba", BOX)])
        row = row_of(measure_recall(data, RecallParams(sample_size=1)), "escoba")
        self.assertEqual((row["sample_frames"], row["instances"], row["detected"], row["recall"]),
                         (1, 2, 1, "0.5000"))
        self.assertEqual((row["query"], row["detector"], row["threshold"]),
                         ("broom", "yoloe", 0.5))

    def test_ignores_proposals_of_another_detector(self):
        data = one_frame("escoba", [BOX], [proposal("f1", "escoba", BOX, detector="coco"),
                                           proposal("f1", "escoba", BOX, detector="sam3")])
        row = row_of(measure_recall(data, RecallParams(sample_size=1)), "escoba")
        self.assertEqual((row["detected"], row["decision"]), (0, "sam3_fallback"))

    def test_ignores_native_proposals_for_every_measured_detector(self):
        native = proposal("f1", "escoba", BOX, detector="native")
        data = one_frame("escoba", [BOX], [native])
        row = row_of(measure_recall(data, RecallParams(sample_size=1)), "escoba")
        self.assertEqual((row["detected"], row["decision"]), (0, "sam3_fallback"))
        data = one_frame("celular", [BOX], [proposal("f1", "celular", BOX, detector="native")])
        row = row_of(measure_recall(data, RecallParams(detector="coco", sample_size=1)),
                     "celular")
        self.assertEqual((row["instances"], row["detected"]), (1, 0))

    def test_native_proposal_next_to_the_detector_one_does_not_change_the_recall(self):
        yoloe = proposal("f1", "escoba", BOX)
        native = proposal("f1", "escoba", FAR, detector="native")
        data = one_frame("escoba", [BOX, FAR], [yoloe, native])
        row = row_of(measure_recall(data, RecallParams(sample_size=1)), "escoba")
        self.assertEqual((row["instances"], row["detected"], row["recall"]), (2, 1, "0.5000"))

    def test_ignores_proposals_of_another_object(self):
        data = one_frame("escoba", [BOX], [proposal("f1", "tripode", BOX)])
        result = measure_recall(data, RecallParams(sample_size=1))
        self.assertEqual(row_of(result, "escoba")["detected"], 0)
        self.assertEqual(row_of(result, "tripode")["sample_frames"], 0)

    def test_proposals_of_another_frame_do_not_match(self):
        data = inputs([proposal("f2", "escoba", BOX)], [frame("f1"), frame("f2")],
                      [reviewed_box("f1", "escoba", BOX)], [status("f1"), status("f2", n_boxes=0)])
        self.assertEqual(row_of(measure_recall(data, RecallParams(sample_size=1)),
                                "escoba")["detected"], 0)

    def test_sample_is_first_n_reviewed_ok_frames_in_review_order(self):
        frames = [frame("f1"), frame("f2"), frame("f3"), frame("f4"), frame("f5"),
                  frame("f6", status="unreadable", size=("", ""))]
        boxes = [reviewed_box(f, "escoba", BOX)
                 for f in ("f1", "f2", "f3", "f4", "f5", "f6", "f7")]
        statuses = [status("f5", n_boxes=0), status("f3"), status("f2", reviewed=False),
                    status("f6"), status("f1"), status("f4"), status("f7")]
        # f5 holds no escoba box in its review (boxes of f5 removed below), f2 not reviewed,
        # f6 unreadable, f7 not processed by the pre-annotation run.
        boxes = [b for b in boxes if b["frame_id"] != "f5"]
        # Only f3 and f1 detected; f4 would be the third frame (beyond the cap).
        proposals = [proposal(f, "escoba", BOX) for f in ("f3", "f1", "f4")]
        result = measure_recall(inputs(proposals, frames, boxes, statuses),
                                RecallParams(sample_size=2))
        row = row_of(result, "escoba")
        self.assertEqual(result.samples["escoba"], ["f3", "f1"])
        self.assertEqual((row["sample_frames"], row["instances"], row["detected"]), (2, 2, 2))
        self.assertEqual(row["decision"], "ok")

    def test_instances_count_every_box_of_the_object_in_sample_frames(self):
        data = inputs([], [frame("f1")],
                      [reviewed_box("f1", "escoba", BOX), reviewed_box("f1", "escoba", FAR),
                       reviewed_box("f1", "tripode", BOX)], [status("f1", n_boxes=3)])
        result = measure_recall(data, RecallParams(sample_size=1))
        self.assertEqual(row_of(result, "escoba")["instances"], 2)
        self.assertEqual(row_of(result, "tripode")["instances"], 1)

    def test_threshold_boundary_equal_is_ok_below_is_fallback(self):
        half = one_frame("escoba", [BOX, FAR], [proposal("f1", "escoba", BOX)])
        self.assertEqual(row_of(measure_recall(half, RecallParams(sample_size=1)),
                                "escoba")["decision"], "ok")
        third = one_frame("escoba", [BOX, FAR, (0, 0, 20, 20)], [proposal("f1", "escoba", BOX)])
        result = measure_recall(third, RecallParams(sample_size=1))
        self.assertEqual((row_of(result, "escoba")["recall"],
                          row_of(result, "escoba")["decision"]), ("0.3333", "sam3_fallback"))
        self.assertEqual(result.sam3_objects, ["escoba"])

    def test_insufficient_sample_takes_precedence_and_still_reports(self):
        data = one_frame("escoba", [BOX], [])
        result = measure_recall(data, RecallParams(sample_size=2))
        row = row_of(result, "escoba")
        self.assertEqual((row["sample_frames"], row["instances"], row["detected"], row["recall"],
                          row["decision"]), (1, 1, 0, "0.0000", "insufficient_sample"))
        self.assertEqual(result.sam3_objects, [])

    def test_zero_instances_leave_recall_empty(self):
        row = row_of(measure_recall(inputs(), RecallParams(sample_size=1)), "billetera")
        self.assertEqual((row["sample_frames"], row["instances"], row["detected"], row["recall"],
                          row["decision"]), (0, 0, 0, "", "insufficient_sample"))

    def test_sam3_objects_keep_catalog_order_and_counts(self):
        data = inputs([proposal("f1", "llaves", BOX)], [frame("f1")],
                      [reviewed_box("f1", o, BOX) for o in ("tripode", "llaves", "escoba")],
                      [status("f1", n_boxes=3)])
        result = measure_recall(data, RecallParams(sample_size=1))
        self.assertEqual(result.sam3_objects, ["escoba", "tripode"])
        self.assertEqual(result.counts["by_decision"],
                         {"ok": 1, "sam3_fallback": 2, "insufficient_sample": 6})
        self.assertEqual(result.counts["objects"], 9)
        self.assertEqual(result.counts["reviewed_frames"], 1)

    def test_size_mismatch_between_proposals_and_review_is_an_error(self):
        data = inputs([], [frame("f1")], [reviewed_box("f1", "escoba", BOX, size=(1280, 960))],
                      [status("f1")])
        with self.assertRaisesRegex(RecallError, r"f1.*1280x960.*640x480"):
            measure_recall(data, RecallParams(sample_size=1))
        bad_proposal = inputs([proposal("f1", "escoba", BOX, size=(320, 240))], [frame("f1")],
                              [reviewed_box("f1", "escoba", BOX)], [status("f1")])
        with self.assertRaisesRegex(RecallError, r"f1.*320x240.*640x480"):
            measure_recall(bad_proposal, RecallParams(sample_size=1))

    def test_rejects_invalid_parameters(self):
        for params, message in [
            (RecallParams(detector="sam3"), "unknown detector 'sam3'"),
            (RecallParams(sample_size=0), "sample size must be an integer >= 1"),
            (RecallParams(threshold=0.0), "threshold must be > 0 and <= 1"),
            (RecallParams(threshold=1.5), "threshold must be > 0 and <= 1"),
            (RecallParams(threshold=float("nan")), "threshold must be > 0 and <= 1"),
            (RecallParams(iou=0.0), "iou must be > 0 and <= 1"),
        ]:
            with self.subTest(message=message), self.assertRaisesRegex(RecallError, message):
                measure_recall(inputs(), params)

    def test_rejects_bad_rows(self):
        bad_reviewed = inputs([], [frame("f1")], [reviewed_box("f1", "escoba", BOX)],
                              [{**status("f1"), "reviewed": "yes"}])
        with self.assertRaisesRegex(RecallError, "reviewed 'yes'"):
            measure_recall(bad_reviewed, RecallParams(sample_size=1))
        bad_number = inputs([], [frame("f1")],
                            [{**reviewed_box("f1", "escoba", BOX), "width": "abc"}],
                            [status("f1")])
        with self.assertRaisesRegex(RecallError, "width 'abc'"):
            measure_recall(bad_number, RecallParams(sample_size=1))
        bad_object = inputs([], [frame("f1")], [reviewed_box("f1", "pistola", BOX)],
                            [status("f1")])
        with self.assertRaisesRegex(RecallError, "object 'pistola'"):
            measure_recall(bad_object, RecallParams(sample_size=1))


if __name__ == "__main__":
    unittest.main()
