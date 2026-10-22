"""The Ultralytics ``data.yaml`` for a materialized dataset (fixed shape, no PyYAML).

The file has no ``path`` key on purpose. Ultralytics (``check_det_dataset``)
takes the dataset root from ``path`` when present, and a relative ``path``
that exists is used as it is, i.e. relative to the *working directory*:
``path: .`` would only work when training is launched from the dataset
folder. Without ``path`` the root is the folder holding ``data.yaml``, so the
exported dataset can be moved and trained from anywhere.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

SPLITS = ("train", "val", "test")
# Plain YAML scalars that need no quoting and cannot be read as another type.
_SAFE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

_HEADER = (
    "# Ultralytics dataset config written by ml.data_cleaning.s10_export.\n"
    "# No 'path' key on purpose: Ultralytics then resolves train/val/test\n"
    "# against the folder of this file, wherever the dataset is moved.\n"
)


def render_data_yaml(classes: Sequence[str]) -> str:
    """Return the ``data.yaml`` text: split folders, ``nc`` and ``names`` by class id.

    Raises:
        ValueError: no classes, a repeated class, or a name that would need YAML quoting.
    """
    if not classes:
        raise ValueError("data.yaml needs at least one class")
    if len(set(classes)) != len(classes):
        raise ValueError(f"repeated class name in {list(classes)}")
    for name in classes:
        if not isinstance(name, str) or not _SAFE_NAME.fullmatch(name):
            raise ValueError(f"class name {name!r} is not a plain identifier")
    lines = [f"{split}: images/{split}" for split in SPLITS]
    lines.append(f"nc: {len(classes)}")
    lines.append("names:")
    lines.extend(f"  {index}: {name}" for index, name in enumerate(classes))
    return _HEADER + "\n".join(lines) + "\n"
