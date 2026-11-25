"""Adapter tests with a fake ``ultralytics`` module (no real models are loaded)."""

from __future__ import annotations

import hashlib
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


class _Sam3Predictor:
    instances: list = []
    load_error = None

    def __init__(self, overrides=None):
        self.overrides = dict(overrides or {})
        self.calls: list = []
        self.results = None
        self.error = None
        _Sam3Predictor.instances.append(self)

    def setup_model(self, model=None, verbose=True):
        self.calls.append(("setup_model",))
        if _Sam3Predictor.load_error is not None:
            raise _Sam3Predictor.load_error

    def set_image(self, image):
        self.calls.append(("set_image", image))
        if self.error is not None:
            raise self.error

    def __call__(self, text=None):
        self.calls.append(("call", list(text)))
        if self.results is not None:
            return self.results
        boxes = types.SimpleNamespace(xyxy=_Tensor([[1.0, 2.0, 30.0, 90.0]]),
                                      conf=_Tensor([0.7]), cls=_Tensor([1.0]))
        return [types.SimpleNamespace(boxes=boxes, names=dict(enumerate(text)))]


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


class Sam3AdapterTest(unittest.TestCase):
    def setUp(self):
        _Model.calls = []
        _Sam3Predictor.instances = []
        _Sam3Predictor.load_error = None
        fake = types.ModuleType("ultralytics")
        fake.YOLO, fake.YOLOE, fake.__version__ = _Model, _Model, "0.fake"
        models = types.ModuleType("ultralytics.models")
        sam = types.ModuleType("ultralytics.models.sam")
        sam.SAM3SemanticPredictor = _Sam3Predictor
        fake.models, models.sam = models, sam
        self.decoded = object()  # stands for the BGR array
        self.imread_calls = []
        utils = types.ModuleType("ultralytics.utils")
        patches = types.ModuleType("ultralytics.utils.patches")
        patches.imread = lambda path: self.imread_calls.append(path) or self.decoded
        fake.utils, utils.patches = utils, patches
        patcher = mock.patch.dict(sys.modules, {"ultralytics": fake, "ultralytics.models": models,
                                                "ultralytics.models.sam": sam,
                                                "ultralytics.utils": utils,
                                                "ultralytics.utils.patches": patches})
        patcher.start()
        self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.image = Path(tmp.name) / "f.jpg"
        self.image.write_bytes(b"x")
        self.weights = Path(tmp.name) / "sam3.pt"
        self.weights.write_bytes(b"weights")

    def sam3_config(self, device="cpu", **detectors) -> PreannotateConfig:
        detectors.setdefault("sam3", {"weights": str(self.weights),
                                      "objects": ["escoba", "baston"]})
        return PreannotateConfig.from_dict({"confidence": 0.3, "imgsz": 320, "device": device,
                                            "detectors": detectors})

    def test_sam3_is_prompted_with_the_routed_queries(self):
        [det] = build_detectors(self.sam3_config())
        [predictor] = _Sam3Predictor.instances
        self.assertEqual(det.name, "sam3")
        self.assertEqual(predictor.overrides, {"model": str(self.weights), "conf": 0.3,
                                               "verbose": False, "device": "cpu"})
        self.assertNotIn("imgsz", predictor.overrides)
        self.assertEqual(predictor.calls, [("setup_model",)])  # loaded before any frame
        out = det.detect(self.image)
        self.assertEqual(self.imread_calls, [str(self.image)])
        self.assertEqual(predictor.calls[1:], [("set_image", self.decoded),
                                               ("call", ["broom", "walking cane"])])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0].query, out[0].confidence, out[0].x1, out[0].y2),
                         ("walking cane", 0.7, 1.0, 90.0))

    def test_sam3_device_is_passed_only_when_configured(self):
        build_detectors(self.sam3_config(device=None))
        self.assertNotIn("device", _Sam3Predictor.instances[0].overrides)

    def test_sam3_info_records_traceability(self):
        [det] = build_detectors(self.sam3_config())
        info = det.info
        self.assertEqual((info["detector"], info["weights"], info["ultralytics"], info["queries"],
                          info["classes"]),
                         ("sam3", str(self.weights), "0.fake", ["broom", "walking cane"], None))
        self.assertEqual(info["weights_sha256"], hashlib.sha256(b"weights").hexdigest())
        self.assertIn("imgsz", info)
        self.assertIn("not passed", info["imgsz"])

    def test_yoloe_is_prompted_only_with_the_remaining_queries(self):
        dets = build_detectors(self.sam3_config(yoloe={"weights": "e.pt"}))
        self.assertEqual([d.name for d in dets], ["yoloe", "sam3"])
        remaining = [o.query for o in objects_for_detector("yoloe")
                     if o.key not in ("escoba", "baston")]
        self.assertEqual(_Model.calls, [("set_classes", remaining)])
        self.assertEqual(dets[0].info["queries"], remaining)

    def test_without_sam3_yoloe_keeps_every_query(self):
        build_detectors(_config(yoloe={"weights": "e.pt"}))
        self.assertEqual(_Model.calls, [("set_classes",
                                         [o.query for o in objects_for_detector("yoloe")])])
        self.assertEqual(_Sam3Predictor.instances, [])

    def test_sam3_load_failure_names_the_weights_and_manual_download(self):
        _Sam3Predictor.load_error = FileNotFoundError("sam3.pt not found")
        with self.assertRaises(PreannotateError) as ctx:
            build_detectors(self.sam3_config())
        message = str(ctx.exception)
        self.assertIn(f"cannot load sam3 weights {str(self.weights)!r}", message)
        self.assertIn("sam3.pt not found", message)
        self.assertIn("not downloaded automatically", message)
        self.assertIn("obtain sam3.pt manually", message)

    def test_sam3_missing_frame_is_oserror(self):
        [det] = build_detectors(self.sam3_config())
        with self.assertRaises(OSError):
            det.detect(self.image.with_name("missing.jpg"))
        self.assertEqual(_Sam3Predictor.instances[0].calls, [("setup_model",)])

    def test_sam3_undecodable_frame_is_oserror(self):
        [det] = build_detectors(self.sam3_config())
        _Sam3Predictor.instances[0].results = []
        with self.assertRaises(OSError) as ctx:
            det.detect(self.image)
        self.assertIn("cannot decode", str(ctx.exception))

    def test_sam3_frame_that_cannot_be_decoded_is_oserror_before_set_image(self):
        # ultralytics only warns on an unreadable path and keeps the previous
        # frame's features, so the adapter decodes the frame itself.
        [det] = build_detectors(self.sam3_config())
        self.decoded = None
        with self.assertRaises(OSError) as ctx:
            det.detect(self.image)
        self.assertIn("cannot decode", str(ctx.exception))
        self.assertEqual(_Sam3Predictor.instances[0].calls, [("setup_model",)])

    def test_sam3_frame_without_boxes_is_not_an_error(self):
        [det] = build_detectors(self.sam3_config())
        _Sam3Predictor.instances[0].results = [types.SimpleNamespace(boxes=None, names={})]
        self.assertEqual(det.detect(self.image), [])

    def test_sam3_inference_failure_is_a_preannotate_error(self):
        [det] = build_detectors(self.sam3_config())
        _Sam3Predictor.instances[0].error = RuntimeError("CUDA out of memory")
        with self.assertRaises(PreannotateError) as ctx:
            det.detect(self.image)
        self.assertIn("sam3 inference failed", str(ctx.exception))
        self.assertIn("CUDA out of memory", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
