"""data.yaml emitter: exact text for the fixed Ultralytics shape."""

from __future__ import annotations

import unittest

from ml.data_cleaning.common.categories import DETECTION_CLASSES
from ml.data_cleaning.s10_export.domain.data_yaml import render_data_yaml

EXPECTED = """\
# Ultralytics dataset config written by ml.data_cleaning.s10_export.
# No 'path' key on purpose: Ultralytics then resolves train/val/test
# against the folder of this file, wherever the dataset is moved.
train: images/train
val: images/val
test: images/test
nc: 3
names:
  0: arma_de_fuego
  1: cuchillo
  2: objeto_no_peligroso
"""


class DataYamlTest(unittest.TestCase):
    def test_exact_text_for_detection_classes(self):
        self.assertEqual(render_data_yaml(DETECTION_CLASSES), EXPECTED)

    def test_names_follow_the_given_order(self):
        text = render_data_yaml(("b", "a"))
        self.assertIn("nc: 2\nnames:\n  0: b\n  1: a\n", text)

    def test_rejects_names_that_need_yaml_quoting(self):
        for bad in ("has space", "colon:", "", "#x"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                render_data_yaml(("ok", bad))

    def test_rejects_no_classes_and_duplicates(self):
        with self.assertRaises(ValueError):
            render_data_yaml(())
        with self.assertRaises(ValueError):
            render_data_yaml(("a", "a"))


if __name__ == "__main__":
    unittest.main()
