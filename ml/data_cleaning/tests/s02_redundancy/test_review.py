"""Domain tests: review pair sampling, judgment validation and the over-pruning report."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s02_redundancy.domain.errors import RedundancyError
from ml.data_cleaning.s02_redundancy.domain.review import (
    REVIEW_COLUMNS, apply_judgment, normalize_judgment, review_report, sample_pairs,
)


def redundancy_row(frame_id: str, split: str = "train", redundant: bool = True) -> dict:
    return {"frame_id": frame_id, "video_id": frame_id.split("_")[0], "split": split,
            "group_id": "g", "representative_frame_id": f"rep_{frame_id}",
            "is_representative": "false", "hamming_to_rep": "1", "mse_to_rep": "2.000",
            "in_event_window": "false", "redundant": "true" if redundant else "false",
            "reason": "near_duplicate" if redundant else "", "selected": "true"}


def index_rows():
    return ([redundancy_row(f"a_{i:03d}") for i in range(40)]
            + [redundancy_row(f"b_{i:03d}", split="val") for i in range(10)]
            + [redundancy_row(f"c_{i:03d}", redundant=False) for i in range(10)]
            + [redundancy_row(f"t_{i:03d}", split="test") for i in range(20)])


def pair(pair_id: str, judgment: str = "") -> dict:
    return {"pair_id": pair_id, "frame_id": f"f{pair_id}", "representative_frame_id": "r",
            "video_id": "v", "split": "train", "judgment": judgment}


class SamplePairsTest(unittest.TestCase):
    def test_sample_is_redundant_train_val_only_and_seeded(self):
        sample = sample_pairs(index_rows(), 30, 42, ("train", "val"))
        self.assertEqual(len(sample), 30)
        self.assertEqual(list(sample[0]), REVIEW_COLUMNS)
        self.assertEqual([r["pair_id"] for r in sample[:2]], ["p001", "p002"])
        self.assertTrue(all(r["frame_id"][0] in "ab" for r in sample))
        self.assertEqual({r["judgment"] for r in sample}, {""})
        self.assertEqual(sample[0]["representative_frame_id"], f"rep_{sample[0]['frame_id']}")
        again = sample_pairs(list(reversed(index_rows())), 30, 42, ("train", "val"))
        self.assertEqual(sample, again)  # independent of the input order
        other = sample_pairs(index_rows(), 30, 7, ("train", "val"))
        self.assertNotEqual([r["frame_id"] for r in sample], [r["frame_id"] for r in other])

    def test_splits_filter(self):
        sample = sample_pairs(index_rows(), 30, 42, ("test",))
        self.assertEqual(len(sample), 20)  # fewer available than asked: all of them
        self.assertEqual({r["split"] for r in sample}, {"test"})

    def test_invalid_size_or_nothing_to_sample(self):
        with self.assertRaises(RedundancyError):
            sample_pairs(index_rows(), 0, 42, ("train",))
        with self.assertRaises(RedundancyError):
            sample_pairs([redundancy_row("c_1", redundant=False)], 30, 42, ("train",))


class JudgmentTest(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(normalize_judgment(" Same "), "same")
        self.assertEqual(normalize_judgment("DIFFERENT"), "different")
        self.assertEqual(normalize_judgment(""), "")
        for bad in ("maybe", "same;different", "1"):
            with self.subTest(bad=bad), self.assertRaises(RedundancyError):
                normalize_judgment(bad)

    def test_apply_judgment_returns_a_copy(self):
        rows = [pair("p001"), pair("p002")]
        updated, value = apply_judgment(rows, "p002", "Different")
        self.assertEqual(value, "different")
        self.assertEqual([r["judgment"] for r in updated], ["", "different"])
        self.assertEqual(rows[1]["judgment"], "")

    def test_apply_judgment_rejects_unknown_pair_or_value(self):
        rows = [pair("p001")]
        for pair_id, judgment in (("p999", "same"), ("p001", "keep"), (1, "same"),
                                  ("p001", None)):
            with self.subTest(pair_id=pair_id, judgment=judgment), \
                    self.assertRaises(RedundancyError):
                apply_judgment(rows, pair_id, judgment)


class ReportTest(unittest.TestCase):
    def test_over_pruning_rate(self):
        rows = [pair("p1", "same"), pair("p2", "different"), pair("p3", "same"),
                pair("p4", "Same"), pair("p5")]
        report = review_report(rows)
        self.assertEqual((report.pairs, report.judged, report.same, report.different),
                         (5, 4, 3, 1))
        self.assertAlmostEqual(report.over_pruning_rate, 0.25)

    def test_nothing_judged_has_no_rate(self):
        self.assertIsNone(review_report([pair("p1")]).over_pruning_rate)

    def test_invalid_values_are_listed(self):
        with self.assertRaisesRegex(RedundancyError, "p2.*p3"):
            review_report([pair("p1", "same"), pair("p2", "x"), pair("p3", "y")])


if __name__ == "__main__":
    unittest.main()
