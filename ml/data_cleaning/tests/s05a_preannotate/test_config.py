"""Tests for the pre-annotation config (strict JSON, shipped default)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from ml.data_cleaning.common.onp_objects import objects_for_detector
from ml.data_cleaning.s05a_preannotate.adapters.json_config import load_config
from ml.data_cleaning.s05a_preannotate.cli import DEFAULT_CONFIG
from ml.data_cleaning.s05a_preannotate.domain.config import PreannotateConfig


def valid() -> dict:
    return {"confidence": 0.25, "imgsz": 640, "device": None,
            "detectors": {"coco": {"weights": "yolo26l.pt"},
                          "yoloe": {"weights": "yoloe-26l-seg.pt"}}}


class ConfigTest(unittest.TestCase):
    def test_shipped_default_loads(self):
        config = load_config(DEFAULT_CONFIG)
        self.assertEqual(config.detector_names, ("coco", "yoloe"))

    def test_from_dict(self):
        config = PreannotateConfig.from_dict(valid())
        self.assertEqual((config.confidence, config.imgsz, config.device), (0.25, 640, None))
        self.assertEqual(config.weights, {"coco": "yolo26l.pt", "yoloe": "yoloe-26l-seg.pt"})

    def test_one_detector_is_enough(self):
        data = valid()
        del data["detectors"]["coco"]
        self.assertEqual(PreannotateConfig.from_dict(data).detector_names, ("yoloe",))

    def test_invalid_values(self):
        cases = {
            "confidence 0": {"confidence": 0},
            "confidence 1": {"confidence": 1},
            "confidence bool": {"confidence": True},
            "imgsz": {"imgsz": 0},
            "device": {"device": 3},
            "no detectors": {"detectors": {}},
            "unknown detector": {"detectors": {"sam3": {"weights": "x.pt"}}},
            "empty weights": {"detectors": {"coco": {"weights": " "}}},
            "extra detector key": {"detectors": {"coco": {"weights": "a.pt", "conf": 1}}},
            "unknown key": {"batch": 4},
        }
        for name, change in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                PreannotateConfig.from_dict({**valid(), **change})

    def test_missing_key(self):
        data = valid()
        del data["imgsz"]
        with self.assertRaises(ValueError):
            PreannotateConfig.from_dict(data)

    def test_load_reports_bad_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "c.json"
            path.write_text("{")
            with self.assertRaises(ValueError):
                load_config(path)
            path.write_text(json.dumps(valid()))
            self.assertEqual(load_config(path).imgsz, 640)


def with_sam3(objects=("escoba", "baston"), yoloe=True) -> dict:
    data = valid()
    if not yoloe:
        del data["detectors"]["yoloe"]
    data["detectors"]["sam3"] = {"weights": "sam3.pt", "objects": list(objects)}
    return data


class Sam3ConfigTest(unittest.TestCase):
    def test_sam3_objects_are_removed_from_the_yoloe_prompts(self):
        config = PreannotateConfig.from_dict(with_sam3())
        self.assertEqual(config.detector_names, ("coco", "yoloe", "sam3"))
        self.assertEqual(config.weights["sam3"], "sam3.pt")
        self.assertEqual(config.sam3_objects, ("escoba", "baston"))
        self.assertEqual([o.key for o in config.objects("sam3")], ["escoba", "baston"])
        self.assertEqual([o.query for o in config.objects("sam3")], ["broom", "walking cane"])
        self.assertEqual([o.key for o in config.objects("yoloe")],
                         ["billetera", "llaves", "linterna", "tarjeta", "taladro", "tripode",
                          "billete"])
        self.assertEqual([o.key for o in config.objects("coco")],
                         [o.key for o in objects_for_detector("coco")])

    def test_detector_order_is_coco_yoloe_sam3(self):
        data = with_sam3()
        data["detectors"] = dict(reversed(list(data["detectors"].items())))
        self.assertEqual(PreannotateConfig.from_dict(data).detector_names,
                         ("coco", "yoloe", "sam3"))

    def test_sam3_without_yoloe_may_take_every_yoloe_object(self):
        keys = [o.key for o in objects_for_detector("yoloe")]
        config = PreannotateConfig.from_dict(with_sam3(keys, yoloe=False))
        self.assertEqual(config.detector_names, ("coco", "sam3"))
        self.assertEqual([o.key for o in config.objects("sam3")], keys)

    def test_round_trip(self):
        data = with_sam3()
        config = PreannotateConfig.from_dict(data)
        self.assertEqual(config.to_dict(), data)
        self.assertEqual(PreannotateConfig.from_dict(config.to_dict()), config)

    def test_without_sam3_prompts_and_detectors_are_unchanged(self):
        config = PreannotateConfig.from_dict(valid())
        self.assertEqual(config.detector_names, ("coco", "yoloe"))
        self.assertEqual(config.sam3_objects, ())
        for name in ("coco", "yoloe"):
            with self.subTest(detector=name):
                self.assertEqual(config.objects(name), objects_for_detector(name))
        self.assertEqual(config.objects("sam3"), ())
        self.assertEqual(config.to_dict(), valid())

    def test_invalid_sam3_entries(self):
        cases = {
            "missing objects": ({"weights": "sam3.pt"}, "missing keys ['objects']"),
            "empty objects": ({"weights": "sam3.pt", "objects": []},
                              "'objects' must be a non-empty list"),
            "objects not a list": ({"weights": "sam3.pt", "objects": "escoba"},
                                   "'objects' must be a non-empty list"),
            "non-string object": ({"weights": "sam3.pt", "objects": [3]},
                                  "'objects' must be a non-empty list"),
            "duplicates": ({"weights": "sam3.pt", "objects": ["escoba", "escoba"]},
                           "duplicated objects ['escoba']"),
            "coco object": ({"weights": "sam3.pt", "objects": ["celular"]},
                            "'celular' is a coco object; only yoloe objects can be routed to sam3"),
            "unknown object": ({"weights": "sam3.pt", "objects": ["pistola"]},
                               "not a non-dangerous object: 'pistola'"),
            "blank weights": ({"weights": "", "objects": ["escoba"]},
                              "detector 'sam3' 'weights' must be a non-empty string"),
            "extra key": ({"weights": "sam3.pt", "objects": ["escoba"], "conf": 0.5},
                          "unknown keys ['conf']"),
        }
        for name, (spec, message) in cases.items():
            data = valid()
            data["detectors"]["sam3"] = spec
            with self.subTest(case=name), self.assertRaises(ValueError) as ctx:
                PreannotateConfig.from_dict(data)
            self.assertIn(message, str(ctx.exception))

    def test_coco_and_yoloe_entries_take_no_objects(self):
        data = valid()
        data["detectors"]["yoloe"]["objects"] = ["escoba"]
        with self.assertRaises(ValueError) as ctx:
            PreannotateConfig.from_dict(data)
        self.assertIn("unknown keys ['objects']", str(ctx.exception))

    def test_yoloe_left_without_objects_is_an_error(self):
        keys = [o.key for o in objects_for_detector("yoloe")]
        with self.assertRaises(ValueError) as ctx:
            PreannotateConfig.from_dict(with_sam3(keys))
        self.assertIn("leaves yoloe without objects", str(ctx.exception))
        self.assertIn("configure only sam3", str(ctx.exception))

    def test_shipped_default_has_no_sam3(self):
        self.assertEqual(load_config(DEFAULT_CONFIG).sam3_objects, ())


if __name__ == "__main__":
    unittest.main()
