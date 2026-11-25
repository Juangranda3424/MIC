"""Adapter: YOLO (COCO) and YOLOE detectors on top of ``ultralytics``.

``ultralytics`` (and with it ``torch``) is imported only inside
``build_detectors``: every other module and the test suite run without it.

- ``coco``: ``YOLO(weights)`` pretrained on COCO, filtered to the COCO class ids
  of the list's ``coco`` queries.
- ``yoloe``: ``YOLOE(weights)`` prompted with the list's ``yoloe`` queries
  (``set_classes``); no class filter.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from ...common.onp_objects import COCO, objects_for_detector
from ..domain.config import PreannotateConfig
from ..domain.errors import PreannotateError
from ..domain.proposals import Detection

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
    return [UltralyticsDetector(name, config, ultralytics) for name in config.detector_names]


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
        queries = [obj.query for obj in objects_for_detector(name)]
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
        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for (x1, y1, x2, y2), conf, cls in zip(result.boxes.xyxy.tolist(),
                                                   result.boxes.conf.tolist(),
                                                   result.boxes.cls.tolist()):
                detections.append(Detection(result.names[int(cls)], float(conf),
                                            x1, y1, x2, y2))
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
