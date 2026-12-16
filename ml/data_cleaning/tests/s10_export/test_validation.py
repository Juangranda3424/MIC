"""Structural validation of a YOLO dataset tree (pure domain)."""

from __future__ import annotations

import unittest

from ml.data_cleaning.s10_export.domain.validation import (
    SplitListing, parse_label, validate_dataset,
)

CLASSES = ("arma_de_fuego", "cuchillo", "objeto_no_peligroso")
GUN = "0 0.5 0.5 0.25 0.25\n"


def listing(split: str, labels: dict[str, str], images: list[str] | None = None,
            unreadable: dict[str, str] | None = None) -> SplitListing:
    stems = list(labels) if images is None else images
    return SplitListing(
        images={s: f"images/{split}/{s}.jpg" for s in stems},
        labels={s: (f"labels/{split}/{s}.txt", text) for s, text in labels.items()},
        unreadable=unreadable or {})


def good() -> dict[str, SplitListing]:
    return {split: listing(split, {"g": GUN, "n": ""}) for split in ("train", "val", "test")}


class ParseLabelTest(unittest.TestCase):
    def test_valid_lines_give_class_ids(self):
        ids, errors = parse_label("0 0.5 0.5 0.2 0.2\n2 0 1 1 0.5\n", 3)
        self.assertEqual((ids, errors), ([0, 2], []))

    def test_empty_text_is_no_object(self):
        self.assertEqual(parse_label("", 3), ([], []))
        self.assertEqual(parse_label("\n", 3), ([], []))

    def test_bad_lines_are_reported_with_line_numbers(self):
        cases = {
            "3 0.5 0.5 0.2 0.2": "class id 3 out of range",
            "-1 0.5 0.5 0.2 0.2": "class id -1 out of range",
            "x 0.5 0.5 0.2 0.2": "class id 'x' is not an integer",
            "0 0.5 0.5 0.2": "expected 5 values",
            "0 0.5 1.5 0.2 0.2": "out of [0, 1]",
            "0 0.5 -0.1 0.2 0.2": "out of [0, 1]",
            "0 0.5 nan 0.2 0.2": "out of [0, 1]",
            "0 0.5 abc 0.2 0.2": "not a number",
        }
        for line, message in cases.items():
            with self.subTest(line=line):
                ids, errors = parse_label(f"0 0.5 0.5 0.1 0.1\n{line}\n", 3)
                self.assertEqual(len(errors), 1, errors)
                self.assertIn("line 2", errors[0])
                self.assertIn(message, errors[0])


class ValidateDatasetTest(unittest.TestCase):
    def test_valid_tree_has_no_errors_and_counts(self):
        result = validate_dataset(good(), CLASSES)
        self.assertTrue(result.ok, result.errors)
        self.assertEqual(result.counts["val"],
                         {"images": 2, "empty_labels": 1, "boxes": {"arma_de_fuego": 1}})

    def test_missing_label_and_orphan_label(self):
        listings = good()
        listings["train"] = listing("train", {"g": GUN, "orphan": ""}, images=["g", "lonely"])
        errors = validate_dataset(listings, CLASSES).errors
        self.assertIn("images/train/lonely.jpg: no label file", errors)
        self.assertIn("labels/train/orphan.txt: no image", errors)

    def test_bad_class_id_names_the_file(self):
        listings = good()
        listings["val"] = listing("val", {"g": "7 0.5 0.5 0.1 0.1\n", "h": GUN})
        errors = validate_dataset(listings, CLASSES).errors
        self.assertEqual(len(errors), 1, errors)
        self.assertTrue(errors[0].startswith("labels/val/g.txt: line 1"), errors)

    def test_out_of_range_value(self):
        listings = good()
        listings["test"] = listing("test", {"g": "0 0.5 0.5 1.2 0.1\n", "h": GUN})
        self.assertFalse(validate_dataset(listings, CLASSES).ok)

    def test_empty_split(self):
        listings = good()
        listings["val"] = listing("val", {})
        self.assertIn("split val has no images", validate_dataset(listings, CLASSES).errors)

    def test_train_only_dataset_is_not_exportable_alone(self):
        listings = {"train": good()["train"]}
        errors = validate_dataset(listings, CLASSES).errors
        self.assertIn("split val has no images", errors)
        self.assertIn("split test has no images", errors)

    def test_missing_split_counts_as_empty(self):
        listings = good()
        del listings["test"]
        self.assertIn("split test has no images", validate_dataset(listings, CLASSES).errors)

    def test_class_present_in_one_split_must_be_in_every_split(self):
        listings = good()
        listings["train"] = listing("train", {"g": GUN, "k": "1 0.5 0.5 0.1 0.1\n"})
        errors = validate_dataset(listings, CLASSES).errors
        self.assertEqual(errors, ("class cuchillo (id 1) has boxes in train but none in val, test",))

    def test_unreadable_image(self):
        listings = good()
        listings["train"] = listing("train", {"g": GUN, "n": ""},
                                    unreadable={"images/train/n.jpg": "cannot identify image"})
        self.assertIn("images/train/n.jpg: unreadable image (cannot identify image)",
                      validate_dataset(listings, CLASSES).errors)

    def test_index_must_match_the_tree(self):
        index = {f"images/{s}/{n}.jpg" for s in ("train", "val", "test") for n in ("g", "n")}
        self.assertTrue(validate_dataset(good(), CLASSES, index).ok)
        index.discard("images/val/n.jpg")
        index.add("images/val/ghost.jpg")
        errors = validate_dataset(good(), CLASSES, index).errors
        self.assertIn("images/val/n.jpg: not in materialized_index.csv", errors)
        self.assertIn("images/val/ghost.jpg: listed in materialized_index.csv but missing", errors)


if __name__ == "__main__":
    unittest.main()
