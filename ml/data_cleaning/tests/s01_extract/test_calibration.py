"""Calibration domain and application tests: sampling, judgment parsing, threshold fitting."""

from __future__ import annotations

import unittest
from collections import Counter

from ml.data_cleaning.s01_extract.application.calibrate import (
    SAMPLE_COLUMNS, build_sample, fit_flags, fit_lines, flag_thresholds, review_frames,
    set_judgment,
)
from ml.data_cleaning.s01_extract.domain.calibration import (
    ABOVE, BELOW, DEFAULT_SPLITS, allocate, apply_judgment, filter_splits, fit_threshold,
    metric_ranges, normalize_judgment, parse_judgment, parse_splits, stratified_sample,
)
from ml.data_cleaning.s01_extract.domain.errors import ExtractError


def index_row(frame_id: str, camera: str, status: str = "kept", **metrics) -> dict:
    """Return a frames_index.csv row with healthy metrics, with overrides."""
    row = {
        "frame_id": frame_id, "video_id": frame_id.rsplit("_f", 1)[0], "split": "train",
        "category": "sin_objeto", "location_id": "P1", "camera_id": camera,
        "source_frame": "0", "t_s": "0.000", "rel_path": f"v/{frame_id}.jpg", "width": "640",
        "height": "480", "sharpness": "100.000", "luma_mean": "120.000",
        "saturated_pct": "0.000", "diff_prev": "", "status": status, "discard_reason": "",
        "flags": "",
    }
    row.update({key: str(value) for key, value in metrics.items()})
    return row


def index_rows(c1: int, c2: int) -> list[dict]:
    return ([index_row(f"a_C1_f{i:05d}", "C1") for i in range(c1)]
            + [index_row(f"b_C2_f{i:05d}", "C2") for i in range(c2)])


def judged(frame_id: str, judgment: str, camera: str = "C1", sharpness=100.0, luma=120.0,
           saturated=0.0) -> dict:
    return {"frame_id": frame_id, "video_id": "v", "split": "train", "camera_id": camera,
            "rel_path": f"v/{frame_id}.jpg", "sharpness": str(sharpness),
            "luma_mean": str(luma), "saturated_pct": str(saturated), "judgment": judgment}


class AllocateTest(unittest.TestCase):
    def test_proportional_largest_remainder(self):
        self.assertEqual(allocate({"C1": 300, "C2": 700}, 100), {"C1": 30, "C2": 70})
        # 100 * 1/3 = 33.3 each: the leftover unit goes to the first stratum by name.
        self.assertEqual(allocate({"A": 1, "B": 1, "C": 1}, 100 // 50), {"A": 1, "B": 1, "C": 0})

    def test_counts_sum_to_size(self):
        counts = allocate({"C1": 4870, "C2": 2409}, 100)
        self.assertEqual(sum(counts.values()), 100)
        self.assertEqual(counts, {"C1": 67, "C2": 33})


class StratifiedSampleTest(unittest.TestCase):
    def test_counts_per_camera(self):
        sample = stratified_sample(index_rows(300, 700), 100, seed=42)
        self.assertEqual(Counter(r["camera_id"] for r in sample), {"C1": 30, "C2": 70})
        self.assertEqual(len({r["frame_id"] for r in sample}), 100)

    def test_deterministic_with_seed_and_input_order(self):
        rows = index_rows(50, 50)
        first = [r["frame_id"] for r in stratified_sample(rows, 10, seed=7)]
        again = [r["frame_id"] for r in stratified_sample(list(reversed(rows)), 10, seed=7)]
        other = [r["frame_id"] for r in stratified_sample(rows, 10, seed=8)]
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)

    def test_size_out_of_range_raises(self):
        with self.assertRaises(ExtractError):
            stratified_sample(index_rows(2, 2), 5, seed=1)
        with self.assertRaises(ExtractError):
            stratified_sample(index_rows(2, 2), 0, seed=1)


class BuildSampleTest(unittest.TestCase):
    def test_only_kept_frames_and_sample_columns(self):
        rows = index_rows(5, 5) + [index_row(f"d_C1_f{i:05d}", "C1", status="discarded")
                                   for i in range(20)]
        sample = build_sample(rows, 10, seed=42)
        self.assertEqual(len(sample), 10)
        self.assertFalse(any(r["frame_id"].startswith("d_") for r in sample))
        self.assertEqual(list(sample[0]), SAMPLE_COLUMNS)
        self.assertTrue(all(r["judgment"] == "" for r in sample))

    def test_default_excludes_test_split(self):
        rows = index_rows(10, 10) + [index_row(f"t_C1_f{i:05d}", "C1", split="test")
                                     for i in range(50)]
        sample = build_sample(rows, 20, seed=42)
        self.assertEqual(Counter(r["split"] for r in sample), {"train": 20})

    def test_custom_splits_keep_camera_stratification(self):
        rows = ([index_row(f"a_C1_f{i:05d}", "C1", split="val") for i in range(30)]
                + [index_row(f"b_C2_f{i:05d}", "C2", split="val") for i in range(10)]
                + index_rows(40, 40))
        sample = build_sample(rows, 8, seed=1, splits=("val",))
        self.assertEqual(Counter(r["split"] for r in sample), {"val": 8})
        self.assertEqual(Counter(r["camera_id"] for r in sample), {"C1": 6, "C2": 2})


class SplitFilterTest(unittest.TestCase):
    def test_default_is_train_and_val(self):
        self.assertEqual(DEFAULT_SPLITS, ("train", "val"))
        self.assertEqual(parse_splits("train,val"), ("train", "val"))

    def test_parse_trims_dedups_and_lowercases(self):
        self.assertEqual(parse_splits(" Val , train,val "), ("val", "train"))

    def test_unknown_or_empty_split_raises(self):
        for text in ("train,holdout", "", " , "):
            with self.subTest(text=text), self.assertRaises(ExtractError) as ctx:
                parse_splits(text)
            self.assertIn("train", str(ctx.exception))

    def test_filter_keeps_only_listed_splits(self):
        rows = [index_row("a_f1", "C1", split="train"), index_row("b_f1", "C1", split="test"),
                index_row("c_f1", "C2", split="val")]
        kept = filter_splits(rows, ("train", "val"))
        self.assertEqual([r["frame_id"] for r in kept], ["a_f1", "c_f1"])


class ParseJudgmentTest(unittest.TestCase):
    def test_valid_values(self):
        self.assertEqual(parse_judgment(" Good "), frozenset())
        self.assertEqual(parse_judgment("blurry"), frozenset({"blurry"}))
        self.assertEqual(parse_judgment("DARK; blurry"), frozenset({"dark", "blurry"}))
        self.assertEqual(parse_judgment("saturated;dark;"), frozenset({"saturated", "dark"}))

    def test_invalid_values(self):
        for text in ("", "   ", "noisy", "good;blurry", "blurry;foo", ";"):
            with self.subTest(text=text), self.assertRaises(ExtractError):
                parse_judgment(text)


class JudgmentUpdateTest(unittest.TestCase):
    def rows(self):
        return [judged("f1", ""), judged("f2", "good"), judged("f3", "")]

    def test_normalize_canonical_order(self):
        self.assertEqual(normalize_judgment(" GOOD "), "good")
        self.assertEqual(normalize_judgment("saturated; Blurry"), "blurry;saturated")
        self.assertEqual(normalize_judgment("  "), "")

    def test_apply_sets_value_without_touching_other_rows(self):
        rows = self.rows()
        updated, value = apply_judgment(rows, "f3", "dark;blurry")
        self.assertEqual(value, "blurry;dark")
        self.assertEqual([r["judgment"] for r in updated], ["", "good", "blurry;dark"])
        self.assertEqual(rows[2]["judgment"], "")  # input rows are not mutated
        self.assertEqual(updated[2]["sharpness"], rows[2]["sharpness"])

    def test_apply_empty_clears(self):
        updated, value = apply_judgment(self.rows(), "f2", "")
        self.assertEqual(value, "")
        self.assertEqual(updated[1]["judgment"], "")

    def test_apply_invalid_or_unknown_frame_raises(self):
        with self.assertRaises(ExtractError):
            apply_judgment(self.rows(), "f1", "good;dark")
        with self.assertRaises(ExtractError):
            apply_judgment(self.rows(), "nope", "good")

    def test_application_helpers(self):
        rows = self.rows()
        updated, value = set_judgment(rows, "f1", "Saturated")
        self.assertEqual(value, "saturated")
        self.assertEqual(review_frames(updated), [
            {"frame_id": "f1", "judgment": "saturated"},
            {"frame_id": "f2", "judgment": "good"},
            {"frame_id": "f3", "judgment": ""},
        ])
        with self.assertRaises(ExtractError):
            set_judgment(rows, "f1", 3)  # non-string payload


class FitThresholdTest(unittest.TestCase):
    def test_perfect_separation_below(self):
        fit = fit_threshold([10, 20, 30, 100, 200], [True, True, False, False, False], BELOW)
        self.assertEqual(fit.threshold, 25.0)
        self.assertEqual((fit.tp, fit.fp, fit.fn), (2, 0, 0))
        self.assertEqual(fit.balanced_accuracy, 1.0)
        self.assertEqual((fit.positives, fit.negatives), (2, 3))

    def test_perfect_separation_above(self):
        fit = fit_threshold([0, 1, 2, 40, 50], [False, False, False, True, True], ABOVE)
        self.assertEqual(fit.threshold, 21.0)
        self.assertEqual(fit.balanced_accuracy, 1.0)

    def test_no_positives_gives_null_with_reason(self):
        fit = fit_threshold([1, 2, 3], [False, False, False], BELOW)
        self.assertIsNone(fit.threshold)
        self.assertIn("no frame judged", fit.reason)

    def test_all_positives_gives_null(self):
        fit = fit_threshold([1, 2, 3], [True, True, True], BELOW)
        self.assertIsNone(fit.threshold)
        self.assertIn("no frame judged without", fit.reason)

    def test_tie_prefers_the_threshold_that_flags_fewer(self):
        # Cut 15 (flags 1: TP) and cut 35 (flags 3: TP, FP, TP) both give
        # balanced accuracy 0.75 ... the conservative cut flags fewer frames.
        values = [10, 20, 30, 40]
        positives = [True, False, True, False]
        fit = fit_threshold(values, positives, BELOW)
        self.assertEqual(fit.threshold, 15.0)
        above = fit_threshold([10, 20, 30, 40], [False, True, False, True], ABOVE)
        self.assertEqual(above.threshold, 35.0)

    def test_constant_metric_gives_null(self):
        fit = fit_threshold([5, 5, 5], [True, False, False], BELOW)
        self.assertIsNone(fit.threshold)


class MetricRangesTest(unittest.TestCase):
    def test_per_camera_min_median_max(self):
        rows = [judged("a", "good", "C1", sharpness=1), judged("b", "good", "C1", sharpness=3),
                judged("c", "good", "C1", sharpness=2), judged("d", "good", "C2", sharpness=9)]
        self.assertEqual(metric_ranges(rows, "sharpness"),
                         {"C1": (3, 1.0, 2.0, 3.0), "C2": (1, 9.0, 9.0, 9.0)})


class FitFlagsTest(unittest.TestCase):
    def rows(self):
        return [
            judged("f1", "blurry", sharpness=10), judged("f2", "blurry; dark", sharpness=20, luma=30),
            judged("f3", "good", sharpness=300), judged("f4", "GOOD", sharpness=400),
            judged("f5", "dark", sharpness=500, luma=20),
        ]

    def test_thresholds_per_flag(self):
        report = fit_flags(self.rows())
        thresholds = flag_thresholds(report)
        self.assertEqual(thresholds["min_sharpness"], 160.0)
        self.assertEqual(thresholds["min_luma"], 75.0)
        self.assertIsNone(thresholds["max_saturated_pct"])
        text = "\n".join(fit_lines(report))
        self.assertIn("blurry", text)
        self.assertIn("C1", text)
        self.assertIn("null", text)

    def test_invalid_judgments_list_frame_ids(self):
        rows = self.rows() + [judged("bad1", ""), judged("bad2", "noisy")]
        with self.assertRaises(ExtractError) as ctx:
            fit_flags(rows)
        self.assertIn("bad1", str(ctx.exception))
        self.assertIn("bad2", str(ctx.exception))

    def test_non_numeric_metric_raises(self):
        rows = self.rows() + [judged("x", "good", sharpness="abc")]
        with self.assertRaises(ExtractError):
            fit_flags(rows)


if __name__ == "__main__":
    unittest.main()
