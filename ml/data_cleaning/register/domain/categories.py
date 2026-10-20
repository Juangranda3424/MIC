"""Domain: unified model categories (PROC-01 "Clases del modelo") as pure rules.

Every dataset class label and every own-recording name code maps to one of
four unified categories. ``sin_objeto`` is the negative class and needs no
bounding-box annotations; the other three do.
"""

from __future__ import annotations

ARMA_DE_FUEGO = "arma_de_fuego"
CUCHILLO = "cuchillo"
OBJETO_NO_PELIGROSO = "objeto_no_peligroso"
SIN_OBJETO = "sin_objeto"

UNIFIED_CATEGORIES = frozenset({ARMA_DE_FUEGO, CUCHILLO, OBJETO_NO_PELIGROSO, SIN_OBJETO})
LABELED_CATEGORIES = frozenset({ARMA_DE_FUEGO, CUCHILLO, OBJETO_NO_PELIGROSO})

SOURCE_CATEGORY_MAP: dict[str, str] = {
    # Public dataset class labels (UCLM, Mock Attack).
    "Handgun": ARMA_DE_FUEGO,
    "Machine_Gun": ARMA_DE_FUEGO,
    "Short_rifle": ARMA_DE_FUEGO,
    "Knife": CUCHILLO,
    "No_Gun": SIN_OBJETO,
    # Own-recording name codes (``<code>_C01_P003_V02_T004``).
    "AF": ARMA_DE_FUEGO,
    "CU": CUCHILLO,
    "ONP": OBJETO_NO_PELIGROSO,
    "SO": SIN_OBJETO,
}


def unify_category(raw: str | None) -> str:
    """Map a raw class label or name code to its unified category.

    Args:
        raw: Dataset class label (e.g. ``"Handgun"``) or own-recording code
            (e.g. ``"AF"``); matching is case-sensitive.

    Returns:
        One of ``UNIFIED_CATEGORIES``, or ``""`` when the label is unknown.
    """
    return SOURCE_CATEGORY_MAP.get(raw or "", "")


def name_prefix(video_id: str) -> str:
    """Return the part of a video id before the first ``_`` (blank if none)."""
    prefix, sep, _ = video_id.partition("_")
    return prefix if sep else ""


def resolve_category(folder: str, video_id: str) -> tuple[str, str]:
    """Resolve the raw and unified category of one video.

    The top-level folder is tried first; when it does not map, the video id
    prefix (own recordings such as ``AF_C01_P003_V02_T004``) is tried.

    Args:
        folder: Top-level folder under the input root (blank for flat layouts).
        video_id: Video identifier (folder name or file stem).

    Returns:
        ``(source_category, category)``. When nothing maps, ``category`` is
        ``""`` and ``source_category`` keeps the folder (or the prefix when
        there is no folder) for traceability.
    """
    prefix = name_prefix(video_id)
    for raw in (folder, prefix):
        unified = unify_category(raw)
        if unified:
            return raw, unified
    return (folder or prefix), ""
