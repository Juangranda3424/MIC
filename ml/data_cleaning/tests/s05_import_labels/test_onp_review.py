"""ONP review as second label source: parsing, frame states (S7, D2) and box rows (S6)."""

from __future__ import annotations

import unittest
from pathlib import Path

from ml.data_cleaning.s05_import_labels.application.import_labels import (
    build_meta, import_labels, summary_lines,
)
from ml.data_cleaning.s05_import_labels.domain.errors import ImportLabelsError
from ml.data_cleaning.s05_import_labels.domain.onp_review import parse_onp_review

from .helpers import (
    FakeReader, document, index_row, manifest_row, onp_review, profile, review_rows,
)

ROOT = Path("/raw")
GUN = "PAH1_C1_P1_V1_HB_1"
EMPTY_VIDEO = "N1_C1_P1_V1_HB_1"
KNIFE = "PAK1_C1_P1_V1_KN_1"
MANIFEST = [manifest_row(GUN), manifest_row(EMPTY_VIDEO, "No_Gun", "sin_objeto"),
            manifest_row(KNIFE, "Knife", "cuchillo")]
GUN_DOC = document({1: (640, 480), 2: (640, 480)}, [(1, [10, 20, 30, 40])])
PHONE = ("celular", [100, 100, 40, 20], (640, 480))


def run(index, onp, documents=None):
    documents = {GUN: GUN_DOC} if documents is None else documents
    return import_labels(index, MANIFEST, ROOT, profile(), FakeReader(documents), onp=onp)


def states(result):
    return {r["frame_id"]: r["label_state"] for r in result.frames}


class ParseOnpReviewTest(unittest.TestCase):
    def test_reviewed_and_pending_frames(self):
        rows = [index_row(GUN, 0), index_row(GUN, 1)]
        status, boxes = review_rows(rows, {rows[0]["frame_id"]: [PHONE]},
                                    pending=(rows[1]["frame_id"],))
        review = parse_onp_review(status, boxes, "onp/v1")
        self.assertEqual(review.frames, {rows[0]["frame_id"]: (GUN, "train")})
        (box,) = review.boxes[rows[0]["frame_id"]]
        self.assertEqual((box.object, box.x, box.y, box.width, box.height, box.img_width,
                          box.img_height), ("celular", 100.0, 100.0, 40.0, 20.0, 640, 480))
        self.assertEqual(review.source, "onp/v1")

    def test_invalid_review_is_rejected(self):
        rows = [index_row(GUN, 0)]
        fid = rows[0]["frame_id"]
        cases = {
            "reviewed value": lambda s, b: s[0].update(reviewed="yes"),
            "box on pending frame": lambda s, b: (s[0].update(reviewed="false"), b),
            "box on unknown frame": lambda s, b: b[0].update(frame_id="ghost"),
            "class": lambda s, b: b[0].update(class_name="arma_de_fuego"),
            "object": lambda s, b: b[0].update(object="martillo"),
            "number": lambda s, b: b[0].update(width="wide"),
            "duplicate frame": lambda s, b: s.append(dict(s[0])),
        }
        for name, mutate in cases.items():
            with self.subTest(case=name):
                status, boxes = review_rows(rows, {fid: [PHONE]})
                mutate(status, boxes)
                with self.assertRaises(ImportLabelsError):
                    parse_onp_review(status, boxes, "onp/v1")

    def test_non_finite_or_negative_box_is_rejected(self):
        rows = [index_row(GUN, 0)]
        for key, value in (("x_min", "nan"), ("y_min", "inf"), ("width", "-20"),
                           ("height", "-1"), ("img_width", "0")):
            with self.subTest(key=key, value=value):
                status, boxes = review_rows(rows, {rows[0]["frame_id"]: [PHONE]})
                boxes[0][key] = value
                with self.assertRaises(ImportLabelsError):
                    parse_onp_review(status, boxes, "onp/v1")


class OnpFrameStatesTest(unittest.TestCase):
    def test_without_review_every_frame_is_unlabeled(self):
        index = [index_row(GUN, 0), index_row(GUN, 1),
                 index_row(EMPTY_VIDEO, 0, category="sin_objeto")]
        result = run(index, None)
        self.assertEqual(set(states(result).values()), {"unlabeled"})
        self.assertEqual(result.errors, [])
        # the native weapon box is kept so no label work is lost
        (box,) = result.boxes
        self.assertEqual(box["box_source"], "native")
        gun0 = next(r for r in result.frames if r["frame_id"] == f"{GUN}_f00000")
        self.assertEqual(gun0["box_count"], "1")

    def test_pending_review_is_unlabeled_even_with_a_weapon(self):
        index = [index_row(GUN, 0)]
        result = run(index, onp_review(index, pending=(f"{GUN}_f00000",)))
        self.assertEqual(states(result), {f"{GUN}_f00000": "unlabeled"})

    def test_reviewed_states(self):
        index = [index_row(GUN, 0), index_row(GUN, 1),
                 index_row(EMPTY_VIDEO, 0, category="sin_objeto"),
                 index_row(EMPTY_VIDEO, 1, category="sin_objeto")]
        onp = onp_review(index, {f"{EMPTY_VIDEO}_f00001": [PHONE]})
        self.assertEqual(states(run(index, onp)), {
            f"{GUN}_f00000": "positive", f"{GUN}_f00001": "empty",
            f"{EMPTY_VIDEO}_f00000": "negative", f"{EMPTY_VIDEO}_f00001": "positive"})

    def test_weapon_video_without_label_file_stays_unlabeled(self):
        index = [index_row(KNIFE, 0, category="cuchillo")]
        result = run(index, onp_review(index, {f"{KNIFE}_f00000": [PHONE]}))
        self.assertEqual(states(result), {f"{KNIFE}_f00000": "unlabeled"})
        # the reviewed ONP box is kept so no review work is lost
        (box,) = result.boxes
        self.assertEqual((box["box_source"], box["original_class"]), ("onp_review", "celular"))
        self.assertEqual(result.frames[0]["box_count"], "1")

    def test_all_reviewed_without_boxes_matches_weapon_only_states(self):
        index = [index_row(GUN, 0), index_row(GUN, 1),
                 index_row(EMPTY_VIDEO, 0, category="sin_objeto")]
        self.assertEqual(sorted(states(run(index, onp_review(index))).values()),
                         ["empty", "negative", "positive"])

    def test_missing_in_labels_wins_over_review(self):
        index = [index_row(GUN, 7)]
        result = run(index, onp_review(index))
        self.assertEqual(states(result), {f"{GUN}_f00007": "missing_in_labels"})
        self.assertEqual(len(result.errors), 1)

    def test_onp_and_native_box_rows(self):
        index = [index_row(GUN, 0, width=1280, height=960)]
        onp = onp_review(index, {f"{GUN}_f00000": [PHONE]})
        result = run(index, onp)
        native, phone = result.boxes
        self.assertEqual((native["box_id"], native["class_name"], native["box_source"],
                          native["original_class"], native["source_annotation_id"]),
                         (f"{GUN}_f00000_b00", "arma_de_fuego", "native", "Handgun", "1"))
        self.assertEqual(phone, {
            "box_id": f"{GUN}_f00000_b01", "frame_id": f"{GUN}_f00000", "video_id": GUN,
            "split": "train", "class_name": "objeto_no_peligroso", "x_min": "200.00",
            "y_min": "200.00", "width": "80.00", "height": "40.00", "img_width": "1280",
            "img_height": "960", "source_annotation_id": "", "clipped": "false",
            "box_source": "onp_review", "original_class": "celular"})
        self.assertEqual(result.frames[0]["box_count"], "2")
        self.assertEqual(result.frames[0]["label_state"], "positive")

    def test_onp_box_clipped_and_dropped(self):
        index = [index_row(EMPTY_VIDEO, 0, category="sin_objeto")]
        boxes = [("botella", [620, 10, 40, 10], (640, 480)),
                 ("llaves", [700, 10, 20, 20], (640, 480))]
        result = run(index, onp_review(index, {f"{EMPTY_VIDEO}_f00000": boxes}))
        (bottle,) = result.boxes
        self.assertEqual((bottle["width"], bottle["clipped"]), ("20.00", "true"))
        self.assertEqual((result.clipped, result.dropped), (1, 1))
        self.assertEqual(result.frames[0]["label_state"], "positive")

    def test_review_of_frame_not_kept_is_error(self):
        kept = [index_row(GUN, 0)]
        extra = [index_row(GUN, 1, status="discarded")]
        result = run(kept + extra, onp_review(kept + extra))
        self.assertEqual(len(result.errors), 1)
        self.assertIn(f"{GUN}_f00001", result.errors[0])
        self.assertIn("onp_review", result.errors[0])

    def test_review_split_mismatch_is_error_and_frame_unlabeled(self):
        index = [index_row(GUN, 0)]
        onp = onp_review([index_row(GUN, 0, split="val")])
        result = run(index, onp)
        self.assertEqual(states(result), {f"{GUN}_f00000": "unlabeled"})
        self.assertEqual(len(result.errors), 1)
        self.assertIn("split", result.errors[0])

    def test_summary_and_meta(self):
        index = [index_row(GUN, 0), index_row(GUN, 1)]
        onp = onp_review(index, {f"{GUN}_f00001": [PHONE]}, pending=(f"{GUN}_f00000",))
        result = run(index, onp)
        text = "\n".join(summary_lines(result))
        self.assertIn("onp review onp/v1: 1 of 2 kept frames reviewed", text)
        self.assertIn("boxes by source: native 1, onp_review 1", text)
        meta = build_meta(result, profile(), "v1", "2026-11-10T00:00:00Z")
        self.assertEqual(meta["inputs"]["onp_review"], "onp/v1")
        self.assertEqual(meta["inputs"]["onp_reviewed_frames"], 1)
        self.assertEqual(meta["boxes"]["by_source"], {"native": 1, "onp_review": 1})
        none_meta = build_meta(run(index, None), profile(), "v1", "2026-11-10T00:00:00Z")
        self.assertIsNone(none_meta["inputs"]["onp_review"])
        self.assertIn("onp review: none given", "\n".join(summary_lines(run(index, None))))


if __name__ == "__main__":
    unittest.main()
