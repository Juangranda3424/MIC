"""Ports of the pre-annotation stage: how a detector reaches the use case."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from .domain.config import PreannotateConfig
from .domain.proposals import Detection


class Detector(Protocol):
    """One pre-annotation detector (``coco`` or ``yoloe``, see ``common/onp_objects.py``).

    ``name`` is the detector name of the object list; ``info`` is its
    traceability record for ``meta.json`` (weights, hash, queries, ...).
    """

    name: str
    info: dict

    def detect(self, image: Path) -> list[Detection]:
        """Detect the detector's objects in one frame (pixel xyxy boxes).

        Raises:
            OSError: The image is missing or cannot be read.
        """
        ...


DetectorFactory = Callable[[PreannotateConfig], list[Detector]]
"""Build the configured detectors (loads the models).

Raises:
    PreannotateError: The runtime or the weights cannot be loaded.
"""
