"""Read label versions, build the inventory, and shape the summary and the meta."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from ...common.csv_io import read_rows
from ..adapters.io import load_meta
from ..domain.errors import InventoryError
from ..domain.inventory import SPLITS, DatasetLabels, InventoryResult

LABEL_FRAME_COLUMNS = ["frame_id", "video_id", "split", "label_state"]
LABEL_BOX_COLUMNS = ["box_id", "frame_id", "video_id", "split", "box_source", "original_class"]
STAGE = "s06_onp_inventory"


def parse_labels_arg(value: str) -> tuple[str, Path]:
    """Parse one ``--labels`` value: ``<name>=<dir>`` or ``<dir>`` (name = folder name).

    Raises:
        InventoryError: Empty name or empty path.
    """
    if "=" in value:
        name, _, path = value.partition("=")
        name, path = name.strip(), path.strip()
    else:
        name, path = Path(value).name, value.strip()
    if not name or not path:
        raise InventoryError(f"--labels expects <name>=<dir> or <dir>, got '{value}'")
    return name, Path(path)


def read_dataset(name: str, labels_dir: Path) -> tuple[DatasetLabels, dict]:
    """Read ``frames.csv``, ``boxes.csv`` and ``meta.json`` of one label version.

    Returns the dataset labels and an ``inputs`` entry for the meta.

    Raises:
        OSError: A CSV cannot be read.
        ValueError: A required column is missing or ``meta.json`` is invalid.
    """
    frames = read_rows(labels_dir / "frames.csv", LABEL_FRAME_COLUMNS, f"{name} frames")
    boxes = read_rows(labels_dir / "boxes.csv", LABEL_BOX_COLUMNS, f"{name} boxes")
    meta = load_meta(labels_dir / "meta.json")
    entry = {"labels_dir": str(labels_dir), "version": meta.get("version"),
             "frames": len(frames), "boxes": len(boxes)}
    return DatasetLabels(name, frames, boxes), entry


def summary_lines(result: InventoryResult) -> list[str]:
    """Human summary printed by the CLI: datasets, totals per split and every gap."""
    totals = result.totals
    lines = [f"datasets: {', '.join(totals['datasets'])}",
             "onp instances: " + ", ".join(f"{s} {totals['onp_instances'][s]}" for s in SPLITS),
             f"cells below minimum: {totals['cells_below_minimum']} of "
             f"{len(result.rows) // max(len(totals['datasets']), 1)}"]
    lines.extend(f"{g['object']} {g['split']}: {g['instances']} of {g['minimum']} "
                 f"(missing {g['missing']})" for g in result.gaps)
    return lines


def build_meta(result: InventoryResult, inputs: dict[str, dict], minimums: dict[str, int],
               runtime_s: float) -> dict:
    """Return the ``meta.json`` payload."""
    return {"stage": STAGE,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "minimums": dict(minimums), "inputs": inputs, "totals": result.totals,
            "runtime_s": runtime_s}
