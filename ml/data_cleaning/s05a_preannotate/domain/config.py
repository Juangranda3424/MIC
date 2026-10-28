"""Domain: the pre-annotation config model (confidence, image size, device, detector weights)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from ...common.onp_objects import DETECTORS

_KEYS = ("confidence", "imgsz", "device", "detectors")
_DETECTOR_KEYS = ("weights",)


@dataclass(frozen=True)
class PreannotateConfig:
    """Settings of the pre-annotation stage.

    ``confidence`` is the minimum score kept (0 < c < 1, passed to the model and
    applied again to every detection), ``imgsz`` the inference size, ``device``
    the ultralytics device (None = its default) and ``detectors`` the
    ``(name, weights)`` pairs to run, in ``DETECTORS`` order.
    """

    confidence: float
    imgsz: int
    device: str | None
    detectors: tuple[tuple[str, str], ...]

    @property
    def detector_names(self) -> tuple[str, ...]:
        """Configured detector names, in ``DETECTORS`` order."""
        return tuple(name for name, _ in self.detectors)

    @property
    def weights(self) -> dict[str, str]:
        """Detector name → weights file or model name."""
        return dict(self.detectors)

    @classmethod
    def from_dict(cls, data: Mapping) -> PreannotateConfig:
        """Build and validate a config from its JSON-like mapping.

        Every key is required.

        Raises:
            ValueError: Not an object, missing or unknown keys, wrong types
                (booleans are not numbers) or values out of range, no detector,
                an unknown detector or blank weights.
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
        unknown = sorted(set(detectors) - set(DETECTORS))
        if unknown:
            raise ValueError(f"config: unknown detectors {unknown}, allowed {list(DETECTORS)}")
        pairs = []
        for name in DETECTORS:
            if name in detectors:
                spec = detectors[name]
                _exact_keys(spec, _DETECTOR_KEYS, f"config: detector '{name}'")
                weights = spec["weights"]
                if not isinstance(weights, str) or not weights.strip():
                    raise ValueError(f"config: detector '{name}' 'weights' must be a non-empty "
                                     f"string, got {weights!r}")
                pairs.append((name, weights))
        return cls(float(confidence), imgsz, device, tuple(pairs))

    def to_dict(self) -> dict:
        """Return the JSON-ready mapping (inverse of ``from_dict``)."""
        return {"confidence": self.confidence, "imgsz": self.imgsz, "device": self.device,
                "detectors": {name: {"weights": weights} for name, weights in self.detectors}}


def _exact_keys(data, keys: tuple[str, ...], where: str) -> None:
    """Raise ValueError unless ``data`` is a mapping with exactly ``keys``."""
    if not isinstance(data, Mapping):
        raise ValueError(f"{where} must be a JSON object, got {data!r}")
    missing = [key for key in keys if key not in data]
    unknown = sorted(set(data) - set(keys))
    if missing or unknown:
        raise ValueError(f"{where}: missing keys {missing}, unknown keys {unknown}; "
                         f"expected exactly {list(keys)}")
