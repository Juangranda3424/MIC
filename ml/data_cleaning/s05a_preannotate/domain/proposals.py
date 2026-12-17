"""Domain: one detector output → one ``objeto_no_peligroso`` proposal (remap, filter, clip)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ...common.categories import OBJETO_NO_PELIGROSO
from ...common.onp_objects import DETECTORS, ONP_OBJECTS, OnpObject, object_for_query
from .errors import PreannotateError

MIN_AREA = 1.0  # px², after clipping (same rule as s05_import_labels)
NATIVE = "native"
"""Detector name of the proposals read from the dataset's own labels (not a catalog detector)."""
NATIVE_CONFIDENCE = 1.0


@dataclass(frozen=True)
class Detection:
    """A raw detection: the detector's class name / prompt, its score and an xyxy pixel box."""

    query: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class Proposal:
    """A box proposed for human review: ONP class, object subtype, top-left pixel box."""

    object_key: str
    class_name: str
    detector: str
    query: str
    confidence: float
    x: float
    y: float
    width: float
    height: float


def to_proposal(detector: str, detection: Detection, img_width: int, img_height: int,
                min_confidence: float,
                objects: Sequence[OnpObject] | None = None) -> Proposal | None:
    """Turn one detection into a proposal, or None when it is dropped.

    The query is remapped to its object and the class is always
    ``objeto_no_peligroso``. ``objects`` are the objects ``detector`` runs
    with (``PreannotateConfig.objects``: YOLOE without the ones routed to
    SAM 3, SAM 3 only those); None means the catalog objects of ``detector``
    (``common/onp_objects.py``), so ``sam3`` needs them. A detection below
    ``min_confidence`` is dropped (equal is kept); the box is clipped to the
    frame and dropped when its area is below 1 px² after clipping.

    ``native`` is not a detector: its proposals come from ``native_proposal``, so
    ``to_proposal`` rejects it like any unknown detector.

    Raises:
        PreannotateError: A non-finite score or coordinate, or a query that is
            not one of ``detector``'s objects.
    """
    values = (detection.confidence, detection.x1, detection.y1, detection.x2, detection.y2)
    if not all(math.isfinite(value) for value in values):
        raise PreannotateError(f"{detector} returned a non-finite detection: {detection}")
    obj = _object_for_query(detector, detection.query, objects)
    if detection.confidence < min_confidence:
        return None
    x1, x2 = _clip(detection.x1, img_width), _clip(detection.x2, img_width)
    y1, y2 = _clip(detection.y1, img_height), _clip(detection.y2, img_height)
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0 or width * height < MIN_AREA:
        return None
    return Proposal(obj.key, OBJETO_NO_PELIGROSO, detector, detection.query,
                    detection.confidence, x1, y1, width, height)


def native_proposal(box) -> Proposal:
    """Turn one native ONP box (``s05_import_labels.application.native_onp.NativeOnpBox``,
    already placed and clipped on the frame) into a proposal.

    The object is the box's ONP object key, the query its raw class and the
    confidence 1.0; the detector confidence filter never applies to it.

    Raises:
        PreannotateError: The object key is not in the closed list.
    """
    if box.object_key not in {obj.key for obj in ONP_OBJECTS}:
        raise PreannotateError(f"native box of {box.raw_class!r} maps to unknown object "
                               f"{box.object_key!r}")
    return Proposal(box.object_key, OBJETO_NO_PELIGROSO, NATIVE, box.raw_class,
                    NATIVE_CONFIDENCE, box.x, box.y, box.width, box.height)


def _object_for_query(detector: str, query: str,
                      objects: Sequence[OnpObject] | None) -> OnpObject:
    """Return the object ``detector`` reports as ``query``.

    Raises:
        PreannotateError: ``query`` is not one of the detector's objects.
    """
    if objects is None:
        if detector in DETECTORS:
            try:
                return object_for_query(detector, query)
            except ValueError as exc:
                raise PreannotateError(str(exc)) from None
        objects = ()
    for obj in objects:
        if obj.query == query:
            return obj
    raise PreannotateError(f"{detector} query {query!r} is not a non-dangerous object "
                           f"routed to it")


def _clip(value: float, limit: int) -> float:
    """Clamp ``value`` to ``0..limit``."""
    return min(max(value, 0.0), float(limit))


NATIVE_DUPLICATE_IOU = 0.5
"""A detector proposal of the same object as a native box with at least this IoU is a duplicate."""


def proposal_iou(a: Proposal, b: Proposal) -> float:
    """Intersection over union of two proposals' pixel boxes; 0 when they only touch."""
    inter_w = min(a.x + a.width, b.x + b.width) - max(a.x, b.x)
    inter_h = min(a.y + a.height, b.y + b.height) - max(a.y, b.y)
    if inter_w <= 0 or inter_h <= 0:
        return 0.0
    inter = inter_w * inter_h
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def drop_native_duplicates(detected: list[Proposal],
                           native: list[Proposal]) -> tuple[list[Proposal], int]:
    """Drop the detector proposals that repeat a native box of one frame.

    A detector proposal is a duplicate when a native proposal has the same
    object and an IoU of at least ``NATIVE_DUPLICATE_IOU``: the hand-labelled
    box is kept, so the reviewer does not see the object twice. Other objects
    in the same place and small overlaps are kept for review.

    Returns:
        ``(kept detector proposals in their order, number dropped)``.
    """
    kept = [p for p in detected
            if not any(n.object_key == p.object_key
                       and proposal_iou(p, n) >= NATIVE_DUPLICATE_IOU for n in native)]
    return kept, len(detected) - len(kept)
