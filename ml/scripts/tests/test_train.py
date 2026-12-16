import tempfile
import unittest
from pathlib import Path

from ml.scripts.train import WEAPON_CLASSES, main, parse_args, test_passes, train_kwargs


class TrainKwargsTest(unittest.TestCase):
    def test_main_variant_trains_all_classes_on_the_merged_dataset(self):
        kwargs = train_kwargs(parse_args([]))
        self.assertNotIn("classes", kwargs)
        self.assertEqual(kwargs["data"], "ml/datasets/processed/merged_v1/data.yaml")
        self.assertEqual(kwargs["name"], "yolo26s_main")
        self.assertEqual(kwargs["batch"], -1)

    def test_no_onp_variant_drops_the_non_dangerous_class(self):
        kwargs = train_kwargs(parse_args(["--variant", "no_onp"]))
        self.assertEqual(kwargs["classes"], [0, 1])
        self.assertEqual(kwargs["name"], "yolo26s_no_onp")

    def test_fractional_batch_is_kept(self):
        self.assertEqual(train_kwargs(parse_args(["--batch", "0.7"]))["batch"], 0.7)


class TestPassesTest(unittest.TestCase):
    def test_both_variants_are_compared_on_weapon_classes_of_the_test_split(self):
        for variant in ("main", "no_onp"):
            passes = dict(test_passes(parse_args(["--variant", variant])))
            with self.subTest(variant=variant):
                self.assertEqual(passes["test, classes 0-1"]["classes"], WEAPON_CLASSES)
                self.assertEqual(passes["test, classes 0-1"]["split"], "test")
        self.assertIn("test, all classes", dict(test_passes(parse_args([]))))
        self.assertNotIn("test, all classes",
                         dict(test_passes(parse_args(["--variant", "no_onp"]))))


class MainTest(unittest.TestCase):
    def test_missing_data_yaml_exits_2_before_loading_ultralytics(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(main(["--data", str(Path(tmp) / "data.yaml")]), 2)


if __name__ == "__main__":
    unittest.main()
