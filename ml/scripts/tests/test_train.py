import importlib.util
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from ml.scripts.train import (
    WEAPON_CLASSES, main, parse_args, photometric_augmentations, test_passes, train_kwargs)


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

    def test_both_variants_rotate_the_training_images(self):
        for variant in ("main", "no_onp"):
            with self.subTest(variant=variant):
                self.assertEqual(train_kwargs(parse_args(["--variant", variant]))["degrees"], 10.0)


@unittest.skipUnless(importlib.util.find_spec("albumentations"), "albumentations not installed")
class PhotometricAugmentationsTest(unittest.TestCase):
    def test_blur_and_contrast_are_active_and_leave_boxes_alone(self):
        import albumentations as A

        transforms = photometric_augmentations()
        self.assertEqual([type(t).__name__ for t in transforms],
                         ["Blur", "RandomBrightnessContrast"])
        for transform in transforms:
            self.assertGreater(transform.p, 0)
            self.assertNotIsInstance(transform, A.DualTransform)
        self.assertEqual(tuple(transforms[1].brightness_limit), (0, 0))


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

    def test_missing_albumentations_exits_2_instead_of_training_without_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data.yaml"
            data.touch()
            out = io.StringIO()
            with mock.patch.dict("sys.modules", {"albumentations": None}), redirect_stdout(out):
                self.assertEqual(main(["--data", str(data)]), 2)
        self.assertIn("albumentations", out.getvalue())


if __name__ == "__main__":
    unittest.main()
