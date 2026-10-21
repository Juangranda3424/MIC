"""Unified model categories (PROC-01 "Clases del modelo"), shared by every stage.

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
