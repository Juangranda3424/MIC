"""Adapter tests with a fake ``ultralytics`` module (no real models are loaded)."""

from __future__ import annotations

import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from ml.data_cleaning.common.onp_objects import objects_for_detector
from ml.data_cleaning.s05a_preannotate.adapters.ultralytics_detectors import build_detectors
from ml.data_cleaning.s05a_preannotate.domain.config import PreannotateConfig
from ml.data_cleaning.s05a_preannotate.domain.errors import PreannotateError

COCO_NAMES = {0: "person", 25: "umbrella", 39: "bottle", 65: "remote", 67: "cell phone",
              78: "hair drier"}


class _Tensor(list):
    def tolist(self):
        return list(self)


class _Model:
    calls: list = []

    def __init__(self, weights):
        self.weights, self.names, self.ckpt_path = weights, dict(COCO_NAMES), None
        self.results = None
        self.error = None

    def set_classes(self, classes):
        self.names = dict(enumerate(classes))
        _Model.calls.append(("set_classes", list(classes)))

    def predict(self, source, **kwargs):
        _Model.calls.append(("predict", source, kwargs))
        if self.error is not None:
            raise self.error
        if self.results is not None:
            return self.results
        boxes = types.SimpleNamespace(xyxy=_Tensor([[1.0, 2.0, 3.0, 4.0]]),
                                      conf=_Tensor([0.8]), cls=_Tensor([67.0]))
        return [types.SimpleNamespace(boxes=boxes, names=self.names)]


def _config(**detectors) -> PreannotateConfig:
    return PreannotateConfig.from_dict({"confidence": 0.3, "imgsz": 320, "device": "cpu",
                                        "detectors": detectors})


class UltralyticsAdapterTest(unittest.TestCase):
    def setUp(self):
        _Model.calls = []
        fake = types.SimpleNamespace(YOLO=_Model, YOLOE=_Model, __version__="0.fake")
        patcher = mock.patch.dict(sys.modules, {"ultralytics": fake})
        patcher.start()
        self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.image = Path(tmp.name) / "f.jpg"
        self.image.write_bytes(b"x")

    def test_coco_filters_its_classes_and_records_meta(self):
        [det] = build_detectors(_config(coco={"weights": "w.pt"}))
        out = det.detect(self.image)
        _, source, kwargs = _Model.calls[-1]
        self.assertEqual(source, str(self.image))
        self.assertEqual(kwargs, {"conf": 0.3, "imgsz": 320, "verbose": False,
                                  "device": "cpu", "classes": [67, 39, 65, 78, 25]})
        self.assertEqual((det.info["weights"], det.info["weights_sha256"], det.info["ultralytics"]),
                         ("w.pt", None, "0.fake"))
        self.assertEqual(det.info["queries"], [o.query for o in objects_for_detector("coco")])
        self.assertEqual((out[0].query, out[0].confidence, out[0].x2), ("cell phone", 0.8, 3.0))

    def test_coco_model_without_a_query_class_is_an_error(self):
        with mock.patch.object(_Model, "__init__", lambda self, w: setattr(self, "names", {0: "x"})):
            with self.assertRaises(PreannotateError) as ctx:
                build_detectors(_config(coco={"weights": "w.pt"}))
        self.assertIn("is it a COCO model?", str(ctx.exception))

    def test_yoloe_is_prompted_with_its_queries_without_class_filter(self):
        [det] = build_detectors(_config(yoloe={"weights": "e.pt"}))
        self.assertEqual(_Model.calls[0], ("set_classes",
                                           [o.query for o in objects_for_detector("yoloe")]))
        det._model.results = [types.SimpleNamespace(
            boxes=types.SimpleNamespace(xyxy=_Tensor([[0, 0, 5, 5]]), conf=_Tensor([0.5]),
                                        cls=_Tensor([2])), names=det._model.names)]
        out = det.detect(self.image)
        self.assertNotIn("classes", _Model.calls[-1][2])
        self.assertEqual(out[0].query, "flashlight")

    def test_missing_frame_is_oserror(self):
        [det] = build_detectors(_config(coco={"weights": "w.pt"}))
        with self.assertRaises(OSError):
            det.detect(self.image.with_name("missing.jpg"))

    def test_undecodable_frame_is_oserror(self):
        # ultralytics only warns on an unreadable image and yields no result at all.
        [det] = build_detectors(_config(coco={"weights": "w.pt"}))
        det._model.results = []
        with self.assertRaises(OSError):
            det.detect(self.image)

    def test_frame_without_boxes_is_not_an_error(self):
        [det] = build_detectors(_config(coco={"weights": "w.pt"}))
        det._model.results = [types.SimpleNamespace(boxes=None, names=det._model.names)]
        self.assertEqual(det.detect(self.image), [])

    def test_inference_failure_is_a_preannotate_error(self):
        [det] = build_detectors(_config(coco={"weights": "w.pt"}))
        det._model.error = RuntimeError("CUDA out of memory")
        with self.assertRaises(PreannotateError) as ctx:
            det.detect(self.image)
        self.assertIn("CUDA out of memory", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
