"""Tests for the pure leakage checks: groups, identical files, near-duplicates, classes."""

from __future__ import annotations

import unittest

import numpy as np

from ml.data_cleaning.s08_materialize.domain.config import MaterializeConfig
from ml.data_cleaning.s08_materialize.domain.leakage import (
    blocking_failed, check_class_coverage, check_groups, check_identical_files,
    check_near_duplicates, cross_split_pairs, run_checks, split_counts,
)
from ml.data_cleaning.s08_materialize.domain.selection import Box, SelectedFrame

GUN = Box("arma_de_fuego", 0, 0, 10, 10)
KNIFE = Box("cuchillo", 0, 0, 10, 10)
# Six 64-bit hashes at least 32 bits apart from each other.
DISTINCT = [0, 2**64 - 1, 0x00000000FFFFFFFF, 0xFFFFFFFF00000000, 0x0000FFFF0000FFFF,
            0xFFFF0000FFFF0000]


def frame(frame_id: str, split: str, boxes=(GUN,), **groups) -> SelectedFrame:
    values = {"video_id": f"v_{split}", "location_id": f"P_{split}", "subject_id": "V1",
              "camera_id": "C1"}
    values.update(groups)
    return SelectedFrame(frame_id=frame_id, video_id=values["video_id"], split=split,
                         rel_path=f"{frame_id}.jpg", width=64, height=48,
                         label_state="positive" if boxes else "negative",
                         boxes=tuple(boxes), groups=values)


def balanced() -> list[SelectedFrame]:
    return [frame(f"{s}{n}", s, boxes=(GUN,) if n == 0 else ())
            for s in ("train", "val", "test") for n in range(2)]


class GroupCheckTest(unittest.TestCase):
    def test_pass_when_each_value_in_one_split(self):
        result = check_groups(balanced(), "location_id", blocking=True)
        self.assertEqual((result.id, result.status), ("group:location_id", "pass"))
        self.assertEqual(result.details["leaks"], {})

    def test_blocking_key_fails(self):
        frames = balanced() + [frame("x", "test", location_id="P_train")]
        result = check_groups(frames, "location_id", blocking=True)
        self.assertEqual(result.status, "fail")
        self.assertEqual(result.details["leaks"], {"P_train": ["train", "test"]})

    def test_subject_shared_everywhere_warns(self):
        result = check_groups(balanced(), "subject_id", blocking=False)
        self.assertEqual(result.status, "warn")
        self.assertEqual(result.details["leaks"], {"V1": ["train", "val", "test"]})

    def test_blank_values_are_ignored(self):
        frames = [frame("a", "train", subject_id=""), frame("b", "val", subject_id="")]
        self.assertEqual(check_groups(frames, "subject_id", blocking=False).status, "pass")


class IdenticalFilesTest(unittest.TestCase):
    def test_same_hash_inside_a_split_passes(self):
        result = check_identical_files(["a", "b", "c"], ["train", "train", "val"],
                                       ["h1", "h1", "h2"])
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.details["collisions"], [])

    def test_same_hash_across_splits_fails(self):
        result = check_identical_files(["a", "b", "c"], ["train", "val", "val"],
                                       ["h1", "h2", "h1"])
        self.assertEqual(result.status, "fail")
        self.assertEqual(result.details["collisions"], [
            {"sha256": "h1", "frames": [["a", "train"], ["c", "val"]]}])


class NearDuplicateTest(unittest.TestCase):
    def test_cross_split_pairs_with_chunking(self):
        rng = np.random.default_rng(0)
        hashes = rng.integers(0, 2**63, size=40, dtype=np.int64).astype(np.uint64)
        hashes[30] = hashes[2] ^ np.uint64(0b111)  # 3 bits from a train frame
        hashes[31] = hashes[3]  # identical pHash, still a pair
        hashes[5] = hashes[4] ^ np.uint64(1)  # same split: ignored
        splits = ["train"] * 20 + ["val"] * 10 + ["test"] * 10
        for chunk in (1, 7, 1000):
            pairs = cross_split_pairs(hashes, splits, max_hamming=4, chunk=chunk)
            self.assertEqual(set(pairs), {("train", "val"), ("train", "test"), ("val", "test")})
            self.assertEqual(pairs[("train", "test")].tolist(), [[2, 30, 3], [3, 31, 0]])
            self.assertEqual(len(pairs[("train", "val")]), 0)

    def test_threshold_is_inclusive(self):
        hashes = np.array([0, 0b11111, 0b1111], dtype=np.uint64)
        pairs = cross_split_pairs(hashes, ["train", "val", "test"], max_hamming=4)
        self.assertEqual(pairs[("train", "val")].tolist(), [])
        self.assertEqual(pairs[("train", "test")].tolist(), [[0, 2, 4]])
        self.assertEqual(pairs[("val", "test")].tolist(), [[1, 2, 1]])

    def test_check_warns_and_samples_deterministically(self):
        ids = [f"f{i}" for i in range(6)]
        splits = ["train", "train", "train", "test", "test", "test"]
        hashes = [0, 1, 0xFFFF0000FFFF0000, 0, 3, 0x0000FFFF0000FFFF]
        result = check_near_duplicates(ids, splits, hashes, max_hamming=2, sample=3, seed=1)
        self.assertEqual(result.status, "warn")
        self.assertEqual(result.details["pairs"], {"train/val": 0, "train/test": 4,
                                                   "val/test": 0})
        self.assertEqual(result.details["frames_involved"]["train/test"], 4)
        self.assertEqual(len(result.details["sample"]), 3)
        self.assertEqual(result.details["sample"], check_near_duplicates(
            ids, splits, hashes, max_hamming=2, sample=3, seed=1).details["sample"])
        first = result.details["sample"][0]
        self.assertEqual(set(first), {"frame_a", "split_a", "frame_b", "split_b", "hamming"})

    def test_check_passes_without_pairs(self):
        result = check_near_duplicates(["a", "b"], ["train", "val"], [0, 2**64 - 1], 4, 50, 0)
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.details["sample"], [])


class ClassCoverageTest(unittest.TestCase):
    def test_pass_when_every_class_with_boxes_is_in_every_split(self):
        result = check_class_coverage(balanced())
        self.assertEqual(result.status, "pass")
        self.assertEqual(result.details["boxes"]["arma_de_fuego"],
                         {"train": 1, "val": 1, "test": 1})
        self.assertNotIn("cuchillo", result.details["boxes"])

    def test_class_missing_from_a_split_fails(self):
        result = check_class_coverage(balanced() + [frame("k", "train", boxes=(KNIFE,))])
        self.assertEqual(result.status, "fail")
        self.assertEqual(result.details["missing"], {"cuchillo": ["val", "test"]})

    def test_empty_split_fails(self):
        frames = [f for f in balanced() if f.split != "test"]
        self.assertEqual(check_class_coverage(frames).details["missing"],
                         {"arma_de_fuego": ["test"]})


class ClassCoverageNotRequiredTest(unittest.TestCase):
    def test_train_only_passes_and_says_it_was_skipped(self):
        frames = [f for f in balanced() if f.split == "train"]
        result = check_class_coverage(frames, required=False)
        self.assertEqual(result.status, "pass")
        self.assertIn("not required", result.message)
        self.assertEqual(result.details["missing"], {"arma_de_fuego": ["val", "test"]})
        self.assertIs(result.details["required"], False)

    def test_still_fails_when_there_is_no_box_at_all(self):
        frames = [frame("n", "train", boxes=())]
        self.assertEqual(check_class_coverage(frames, required=False).status, "fail")

    def test_default_still_requires_every_split(self):
        frames = [f for f in balanced() if f.split == "train"]
        self.assertEqual(check_class_coverage(frames).status, "fail")
        self.assertNotIn("required", check_class_coverage(balanced()).details)

    def test_run_checks_follows_the_config(self):
        frames = [f for f in balanced() if f.split == "train"]
        sha = [f"h{i}" for i in range(len(frames))]
        hashes = DISTINCT[:len(frames)]

        def coverage(config):
            return {r.id: r.status for r in run_checks(frames, sha, hashes, config)}["class_coverage"]
        self.assertEqual(coverage(MaterializeConfig()), "fail")
        self.assertEqual(coverage(MaterializeConfig(require_class_coverage=False)), "pass")


class RunChecksTest(unittest.TestCase):
    def test_counts_per_split(self):
        counts = split_counts(balanced())
        self.assertEqual(counts["train"], {"images": 2, "positive": 1, "empty": 0,
                                           "negative": 1, "boxes": {"arma_de_fuego": 1}})

    def test_uclm_like_data_warns_but_does_not_block(self):
        frames = balanced()
        results = run_checks(frames, [f"h{i}" for i in range(6)],
                             DISTINCT, MaterializeConfig())
        by_id = {r.id: r.status for r in results}
        self.assertEqual(by_id, {"group:video_id": "pass", "group:location_id": "pass",
                                 "group:subject_id": "warn", "group:camera_id": "warn",
                                 "identical_files": "pass", "near_duplicates": "pass",
                                 "class_coverage": "pass"})
        self.assertFalse(blocking_failed(results))

    def test_identical_file_blocks(self):
        results = run_checks(balanced(), ["h"] * 6, DISTINCT,
                             MaterializeConfig())
        self.assertTrue(blocking_failed(results))


if __name__ == "__main__":
    unittest.main()
