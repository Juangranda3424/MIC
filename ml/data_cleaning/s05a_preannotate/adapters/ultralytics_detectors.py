"""Adapter: YOLO (COCO), YOLOE and SAM 3 detectors on top of ``ultralytics``.

``ultralytics`` (and with it ``torch``) is imported only inside
``build_detectors``: every other module and the test suite run without it.

- ``coco``: ``YOLO(weights)`` pretrained on COCO, filtered to the COCO class ids
  of the list's ``coco`` queries.
- ``yoloe``: ``YOLOE(weights)`` prompted with the list's ``yoloe`` queries
  (``set_classes``) minus the objects routed to ``sam3``; no class filter.
- ``sam3`` (optional, PROC-01 fallback): ``SAM3SemanticPredictor`` prompted
  with the same text queries of the routed objects; its mask-derived boxes
  become detections. It runs at its own input size (``imgsz`` is not passed:
  SAM 3 needs a square multiple of 14). ``sam3.pt`` is not downloaded by
  ultralytics: it must be obtained by hand.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ...common.onp_objects import COCO, SAM3
from ..domain.config import PreannotateConfig
from ..domain.errors import PreannotateError
from ..domain.proposals import Detection

SAM3_WEIGHTS_HINT = ("SAM 3 weights are not downloaded automatically: obtain sam3.pt "
                     "manually and set its path in the sam3 'weights'")
SAM3_IMGSZ_NOTE = "not passed; SAM 3 uses its default input size (square, multiple of 14)"
INSTALL_HINT = ("ultralytics is not installed in this Python; only this stage needs it: "
                "run it with an environment that has it (e.g. ml/.venv/bin/python) or "
                "pip install ultralytics")


def build_detectors(config: PreannotateConfig) -> list[UltralyticsDetector]:
    """Load one detector per configured name, in ``DETECTORS`` order.

    Raises:
        PreannotateError: ``ultralytics`` is not installed, a model cannot be
            loaded or a COCO query is not a class of the COCO model.
    """
    try:
        import ultralytics
    except ImportError as exc:
        raise PreannotateError(f"{INSTALL_HINT} ({exc})") from None
    return [Sam3Detector(config, ultralytics) if name == SAM3
            else UltralyticsDetector(name, config, ultralytics)
            for name in config.detector_names]


class UltralyticsDetector:
    """One loaded ultralytics model with its queries (see module docstring)."""

    def __init__(self, name: str, config: PreannotateConfig, ultralytics) -> None:
        """Load the model of detector ``name``.

        Raises:
            PreannotateError: The model cannot be loaded or a COCO query is
                missing from ``model.names``.
        """
        self.name = name
        self._config = config
        weights = config.weights[name]
        queries = [obj.query for obj in config.objects(name)]
        self._classes: list[int] | None = None
        try:
            if name == COCO:
                self._model = ultralytics.YOLO(weights)
            else:
                self._model = ultralytics.YOLOE(weights)
                self._model.set_classes(list(queries))
        except Exception as exc:  # ultralytics raises many types on bad or missing weights
            raise PreannotateError(f"cannot load {name} weights {weights!r}: {exc}") from exc
        if name == COCO:
            self._classes = _class_ids(self._model.names, queries)
        self.info = {"detector": name, "weights": weights,
                     "weights_sha256": _sha256(getattr(self._model, "ckpt_path", None) or weights),
                     "ultralytics": getattr(ultralytics, "__version__", None),
                     "queries": queries, "classes": self._classes}

    def detect(self, image: Path) -> list[Detection]:
        """Run the model on one frame and return its boxes (pixel xyxy).

        Raises:
            OSError: The image is missing or cannot be decoded (ultralytics only
                warns on an unreadable image and returns no result at all).
            PreannotateError: Inference failed (e.g. CUDA out of memory).
        """
        if not image.is_file():
            raise OSError(f"cannot read {image}: no such file")
        kwargs = {"conf": self._config.confidence, "imgsz": self._config.imgsz,
                  "verbose": False}
        if self._config.device is not None:
            kwargs["device"] = self._config.device
        if self._classes is not None:
            kwargs["classes"] = self._classes
        try:
            results = list(self._model.predict(str(image), **kwargs))
        except OSError:
            raise
        except Exception as exc:  # torch/ultralytics raise many types (RuntimeError, ...)
            raise PreannotateError(f"{self.name} inference failed on {image}: {exc}") from exc
        if not results:
            raise OSError(f"cannot decode {image}")
        return _detections(results)


class Sam3Detector:
    """SAM 3 prompted with the text queries of the objects routed to it."""

    name = SAM3

    def __init__(self, config: PreannotateConfig, ultralytics) -> None:
        """Load SAM 3 now, so missing weights fail before any frame is processed.

        Raises:
            PreannotateError: The predictor or ``sam3.pt`` cannot be loaded.
        """
        weights = config.weights[SAM3]
        self._queries = [obj.query for obj in config.objects(SAM3)]
        overrides = {"model": weights, "conf": config.confidence, "verbose": False}
        if config.device is not None:
            overrides["device"] = config.device
        try:
            from ultralytics.models.sam import SAM3SemanticPredictor
            from ultralytics.utils.patches import imread
            self._imread = imread
            self._predictor = SAM3SemanticPredictor(overrides=overrides)
            self._predictor.setup_model(verbose=False)
        except Exception as exc:  # missing sam3.pt, old ultralytics, missing extras, ...
            raise PreannotateError(f"cannot load {SAM3} weights {weights!r}: {exc}; "
                                   f"{SAM3_WEIGHTS_HINT}") from exc
        self.info = {"detector": SAM3, "weights": weights, "weights_sha256": _sha256(weights),
                     "ultralytics": getattr(ultralytics, "__version__", None),
                     "queries": list(self._queries), "classes": None,
                     "imgsz": SAM3_IMGSZ_NOTE}

    def detect(self, image: Path) -> list[Detection]:
        """Run SAM 3 on one frame and return its boxes (pixel xyxy).

        Raises:
            OSError: The image is missing or yields no result.
            PreannotateError: Inference failed (e.g. CUDA out of memory).
        """
        if not image.is_file():
            raise OSError(f"cannot read {image}: no such file")
        # Decode here: on an unreadable path ultralytics only warns and keeps
        # the previous frame's features, so set_image would reuse them.
        frame = self._imread(str(image))
        if frame is None:
            raise OSError(f"cannot decode {image}")
        try:
            self._predictor.set_image(frame)
            results = list(self._predictor(text=list(self._queries)))
        except OSError:
            raise
        except Exception as exc:  # torch/ultralytics raise many types (RuntimeError, ...)
            raise PreannotateError(f"{SAM3} inference failed on {image}: {exc}") from exc
        if not results:
            raise OSError(f"cannot decode {image}")
        return _detections(results)


def _detections(results) -> list[Detection]:
    """Turn ultralytics results into detections named by ``result.names``."""
    detections = []
    for result in results:
        if result.boxes is None:
            continue
        for (x1, y1, x2, y2), conf, cls in zip(result.boxes.xyxy.tolist(),
                                               result.boxes.conf.tolist(),
                                               result.boxes.cls.tolist()):
            detections.append(Detection(result.names[int(cls)], float(conf), x1, y1, x2, y2))
    return detections


def _class_ids(names, queries: list[str]) -> list[int]:
    """Map every COCO query to its class id in ``model.names`` (dict id → name or list).

    Raises:
        PreannotateError: A query is not a class of the model.
    """
    by_name = {name: int(idx) for idx, name in
               (enumerate(names) if isinstance(names, (list, tuple)) else names.items())}
    missing = [query for query in queries if query not in by_name]
    if missing:
        raise PreannotateError(f"COCO model has no classes {missing}; is it a COCO model?")
    return [by_name[query] for query in queries]


def _sha256(path) -> str | None:
    """Return the sha256 of ``path`` when it is a file, else None (model fetched by name)."""
    file = Path(str(path))
    if not file.is_file():
        return None
    digest = hashlib.sha256()
    with file.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
