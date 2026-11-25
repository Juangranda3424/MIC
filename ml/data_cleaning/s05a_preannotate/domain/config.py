"""Domain: the pre-annotation config model (confidence, image size, device, detector weights)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ...common.onp_objects import (
    DETECTORS, SAM3, YOLOE, OnpObject, objects_for_detector, onp_object,
)

_KEYS = ("confidence", "imgsz", "device", "detectors")
_DETECTOR_KEYS = ("weights",)
_SAM3_KEYS = ("weights", "objects")
DETECTOR_ORDER = (*DETECTORS, SAM3)


@dataclass(frozen=True)
class PreannotateConfig:
    """Settings of the pre-annotation stage.

    ``confidence`` is the minimum score kept (0 < c < 1, passed to the model and
    applied again to every detection), ``imgsz`` the inference size, ``device``
    the ultralytics device (None = its default) and ``detectors`` the
    ``(name, weights)`` pairs to run, in ``DETECTOR_ORDER`` order.
    ``sam3_objects`` are the ``yoloe`` object keys routed to the optional SAM 3
    detector (PROC-01 fallback); they are removed from the YOLOE prompts.
    """

    confidence: float
    imgsz: int
    device: str | None
    detectors: tuple[tuple[str, str], ...]
    sam3_objects: tuple[str, ...] = ()

    @property
    def detector_names(self) -> tuple[str, ...]:
        """Configured detector names, in ``DETECTOR_ORDER`` order."""
        return tuple(name for name, _ in self.detectors)

    @property
    def weights(self) -> dict[str, str]:
        """Detector name → weights file or model name."""
        return dict(self.detectors)

    def objects(self, detector: str) -> tuple[OnpObject, ...]:
        """Return the objects ``detector`` pre-annotates with this config.

        ``coco``: its catalog objects; ``yoloe``: its catalog objects minus the
        ones routed to SAM 3; ``sam3``: the routed objects, in config order.

        Raises:
            ValueError: Unknown detector.
        """
        if detector == SAM3:
            return tuple(onp_object(key) for key in self.sam3_objects)
        return tuple(o for o in objects_for_detector(detector) if o.key not in self.sam3_objects)

    @classmethod
    def from_dict(cls, data: Mapping) -> PreannotateConfig:
        """Build and validate a config from its JSON-like mapping.

        Every key is required. ``coco`` and ``yoloe`` take exactly
        ``{"weights"}``; the optional ``sam3`` takes ``{"weights", "objects"}``
        with a non-empty list of unique ``yoloe`` object keys.

        Raises:
            ValueError: Not an object, missing or unknown keys, wrong types
                (booleans are not numbers) or values out of range, no detector,
                an unknown detector, blank weights, invalid ``sam3`` objects,
                or ``sam3`` taking every object of a configured ``yoloe``.
        """
        _exact_keys(data, _KEYS, "config")
        confidence = data["confidence"]
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) \
                or not 0 < confidence < 1:
            raise ValueError(f"config: 'confidence' must be a number in (0, 1), "
                             f"got {confidence!r}")
        imgsz = data["imgsz"]
        if isinstance(imgsz, bool) or not isinstance(imgsz, int) or imgsz <= 0:
            raise ValueError(f"config: 'imgsz' must be a positive integer, got {imgsz!r}")
        device = data["device"]
        if device is not None and (not isinstance(device, str) or not device.strip()):
            raise ValueError(f"config: 'device' must be a non-empty string or null, "
                             f"got {device!r}")
        detectors = data["detectors"]
        if not isinstance(detectors, Mapping) or not detectors:
            raise ValueError(f"config: 'detectors' must be a non-empty object, got {detectors!r}")
        unknown = sorted(set(detectors) - set(DETECTOR_ORDER))
        if unknown:
            raise ValueError(f"config: unknown detectors {unknown}, allowed {list(DETECTOR_ORDER)}")
        pairs, sam3_objects = [], ()
        for name in DETECTOR_ORDER:
            if name in detectors:
                spec = detectors[name]
                where = f"config: detector '{name}'"
                _exact_keys(spec, _SAM3_KEYS if name == SAM3 else _DETECTOR_KEYS, where)
                weights = spec["weights"]
                if not isinstance(weights, str) or not weights.strip():
                    raise ValueError(f"{where} 'weights' must be a non-empty "
                                     f"string, got {weights!r}")
                if name == SAM3:
                    sam3_objects = _sam3_objects(spec["objects"], where)
                pairs.append((name, weights))
        if YOLOE in detectors and \
                all(o.key in sam3_objects for o in objects_for_detector(YOLOE)):
            raise ValueError("config: detector 'sam3' takes every yoloe object, which leaves "
                             "yoloe without objects; configure only sam3 instead")
        return cls(float(confidence), imgsz, device, tuple(pairs), sam3_objects)

    def to_dict(self) -> dict:
        """Return the JSON-ready mapping (inverse of ``from_dict``)."""
        detectors = {}
        for name, weights in self.detectors:
            detectors[name] = {"weights": weights}
            if name == SAM3:
                detectors[name]["objects"] = list(self.sam3_objects)
        return {"confidence": self.confidence, "imgsz": self.imgsz, "device": self.device,
                "detectors": detectors}


def _sam3_objects(objects, where: str) -> tuple[str, ...]:
    """Validate the ``sam3`` object list: unique ``yoloe`` object keys.

    Raises:
        ValueError: Not a non-empty list of strings, duplicates, an unknown
            object or an object of another detector.
    """
    if not isinstance(objects, list) or not objects \
            or not all(isinstance(key, str) for key in objects):
        raise ValueError(f"{where} 'objects' must be a non-empty list of object keys, "
                         f"got {objects!r}")
    duplicated = sorted({key for key in objects if objects.count(key) > 1})
    if duplicated:
        raise ValueError(f"{where} has duplicated objects {duplicated}")
    for key in objects:
        try:
            detector = onp_object(key).detector
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
        if detector != YOLOE:
            raise ValueError(f"{where}: {key!r} is a {detector} object; only {YOLOE} "
                             f"objects can be routed to {SAM3}")
    return tuple(objects)


def _exact_keys(data, keys: tuple[str, ...], where: str) -> None:
    """Raise ValueError unless ``data`` is a mapping with exactly ``keys``."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{where} must be a JSON object, got {data!r}")
    missing = [key for key in keys if key not in data]
    unknown = sorted(set(data) - set(keys))
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}; "
                         f"expected exactly {list(keys)}")
