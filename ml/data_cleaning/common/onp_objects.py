"""Closed list of non-dangerous objects (PROC-01 "Definición de clases y etiquetado").

``objeto_no_peligroso`` is not "anything that is not a weapon": it is this list
of objects that can be mistaken for a weapon by their shape or by how they are
held. Every detection of one of them is remapped to ``objeto_no_peligroso``;
the object ``key`` is kept as the box subtype.

Each object is pre-annotated by one detector (PROC-01 table):

- ``coco``: a YOLO model pretrained on COCO, filtered to the COCO class ``query``.
- ``yoloe``: YOLOE, open vocabulary, prompted with the text ``query``.

PROC-01 fallback: a ``yoloe`` object whose YOLOE recall is below the threshold
is pre-annotated by SAM 3 (``SAM3``) with the same text ``query``. That routing
is opt-in per object in the pre-annotation config, not part of this list, so
``DETECTORS`` and the lookups below only know ``coco`` and ``yoloe``.

Queries are in English (COCO class names; YOLOE text prompts).
"""

from __future__ import annotations

from dataclasses import dataclass

COCO = "coco"
YOLOE = "yoloe"
DETECTORS = (COCO, YOLOE)
SAM3 = "sam3"  # fallback for yoloe objects, routed by the pre-annotation config

ARMA_CORTA = "arma_corta"
ARMA_LARGA = "arma_larga"


@dataclass(frozen=True)
class OnpObject:
    """One object of the list: subtype key, the weapon it resembles, detector and query."""

    key: str
    confused_with: str
    detector: str
    query: str


ONP_OBJECTS = (
    OnpObject("celular", ARMA_CORTA, COCO, "cell phone"),
    OnpObject("billetera", ARMA_CORTA, YOLOE, "wallet"),
    OnpObject("llaves", ARMA_CORTA, YOLOE, "keys"),
    OnpObject("botella", ARMA_CORTA, COCO, "bottle"),
    OnpObject("control_remoto", ARMA_CORTA, COCO, "remote"),
    OnpObject("linterna", ARMA_CORTA, YOLOE, "flashlight"),
    OnpObject("tarjeta", ARMA_CORTA, YOLOE, "card"),
    OnpObject("secador", ARMA_CORTA, COCO, "hair drier"),
    OnpObject("taladro", ARMA_CORTA, YOLOE, "power drill"),
    OnpObject("paraguas", ARMA_LARGA, COCO, "umbrella"),
    OnpObject("escoba", ARMA_LARGA, YOLOE, "broom"),
    OnpObject("baston", ARMA_LARGA, YOLOE, "walking cane"),
    OnpObject("tripode", ARMA_LARGA, YOLOE, "tripod"),
    OnpObject("billete", ARMA_CORTA, YOLOE, "banknote"),
)
"""The objects in PROC-01 table order; ``billete`` is appended last (labelled in the Sohas
dataset) so the earlier objects keep their order and category ids (``celular`` = 1)."""


def onp_object(key: str) -> OnpObject:
    """Return the object with subtype ``key``.

    Raises:
        ValueError: ``key`` is not in the list.
    """
    for obj in ONP_OBJECTS:
        if obj.key == key:
            return obj
    raise ValueError(f"not a non-dangerous object: {key!r} "
                     f"(expected one of {', '.join(o.key for o in ONP_OBJECTS)})")


def objects_for_detector(detector: str) -> tuple[OnpObject, ...]:
    """Return the objects pre-annotated by ``detector``, in list order.

    Raises:
        ValueError: Unknown detector.
    """
    if detector not in DETECTORS:
        raise ValueError(f"unknown detector {detector!r} (expected one of {', '.join(DETECTORS)})")
    return tuple(o for o in ONP_OBJECTS if o.detector == detector)


def object_for_query(detector: str, query: str) -> OnpObject:
    """Return the object a detector reports as ``query`` (COCO class name or YOLOE prompt).

    Raises:
        ValueError: Unknown detector, or ``query`` is not one of its objects.
    """
    for obj in objects_for_detector(detector):
        if obj.query == query:
            return obj
    raise ValueError(f"{detector} query {query!r} is not a non-dangerous object")
