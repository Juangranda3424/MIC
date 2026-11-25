"""Read label versions, build the inventory, and shape the summary and the meta."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from ...common.csv_io import read_rows
from ..adapters.io import load_meta
from ..domain.errors import InventoryError
from ..domain.inventory import SPLITS, DatasetLabels, InventoryResult
from ..domain.take_check import MANIFEST_COLUMNS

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


def parse_manifest_arg(value: str) -> tuple[str, Path]:
    """Parse one ``--manifest`` value: ``<name>=<file>`` (name = a ``--labels`` dataset).

    Raises:
        InventoryError: No ``=``, empty name or empty path.
    """
    name, sep, path = value.partition("=")
    name, path = name.strip(), path.strip()
    if not sep or not name or not path:
        raise InventoryError(f"--manifest expects <name>=<file>, got '{value}'")
    return name, Path(path)


def read_manifest(name: str, path: Path) -> list[dict]:
    """Read the ``s00_register --take-objects`` manifest of dataset ``name``.

    Raises:
        OSError: The CSV cannot be read.
        ValueError: A required column (``onp_object`` included) is missing.
    """
    return read_rows(path, MANIFEST_COLUMNS, f"{name} manifest")


def take_check_lines(checked: int, flagged: list[dict]) -> list[str]:
    """Summary lines of the take cross-check: counts, then one line per flagged take."""
    lines = [f"onp takes checked: {checked}", f"onp takes without their object: {len(flagged)}"]
    lines.extend(f"{t['dataset']} {t['video_id']} take {t['take_id']} ({t['object']}): "
                 f"{t['instances']} instances in {t['reviewed_frames']} reviewed frames"
                 for t in flagged)
    return lines
