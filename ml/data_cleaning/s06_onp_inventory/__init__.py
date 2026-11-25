"""ONP inventory stage (s06): reviewed non-dangerous objects per object x split x dataset.

Reads one or more label versions written by ``s05_import_labels`` (after the
CVAT review) and reports how many reviewed ``objeto_no_peligroso`` instances
every object of the list has in every split and dataset, plus the cells below
the minimum, so the own recordings fill the gaps of the public datasets.

Layers: ``domain`` (counting and gap rules), ``adapters`` (meta JSON and
atomic outputs), ``application`` (read label versions, summary, meta) and
``cli``. Run with ``python -m ml.data_cleaning.s06_onp_inventory``.
"""

from .application.build_report import parse_labels_arg, read_dataset, summary_lines
from .domain.errors import InventoryError
from .domain.inventory import (
    DEFAULT_MINIMUMS, GAP_COLUMNS, INVENTORY_COLUMNS, SPLITS, DatasetLabels, InventoryResult,
    build_inventory,
)

__all__ = [
    "DEFAULT_MINIMUMS", "GAP_COLUMNS", "INVENTORY_COLUMNS", "SPLITS", "DatasetLabels",
    "InventoryError", "InventoryResult", "build_inventory", "parse_labels_arg", "read_dataset",
    "summary_lines",
]
