"""Adapter: follow the ONP review provenance from a labels ``meta.json`` (S10).

The chain is labels ``meta.json`` ``inputs.onp_review`` (an ``s05r_review
import`` folder) → its ``meta.json`` ``inputs.batches_meta`` (the ``s05r_review
export`` meta) → its ``source.meta`` (the ``s05a_preannotate`` meta). Every
link must exist and be a readable JSON object; a broken link is a ValueError
whose message starts with ``ONP provenance:``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .files import load_json

PREFIX = "ONP provenance"


@dataclass(frozen=True)
class OnpMetas:
    """The three metas of the chain with the paths they were read from."""

    review_path: Path
    review: dict
    export_path: Path
    export: dict
    preannotate_path: Path
    preannotate: dict


def _link(meta: dict, keys: tuple[str, ...]):
    value = meta
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _read(path: Path, origin: str) -> dict:
    if not path.is_file():
        raise ValueError(f"{PREFIX}: {path} not found (from {origin})")
    try:
        data = load_json(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"{PREFIX}: cannot read {path} (from {origin}): {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{PREFIX}: {path} is not a JSON object (from {origin})")
    return data


def _next(meta: dict, path: Path, keys: tuple[str, ...],
          resolve: Callable[[str], Path]) -> tuple[Path, dict]:
    link = _link(meta, keys)
    name = ".".join(keys)
    if not isinstance(link, str) or not link:
        raise ValueError(f"{PREFIX}: {path} has no {name}")
    target = resolve(link)
    return target, _read(target, f"{path} {name}")


def read_onp_chain(onp_review: str, resolve: Callable[[str], Path]) -> OnpMetas:
    """Read the chain that starts at a labels meta's ``inputs.onp_review``.

    Args:
        onp_review: The recorded ``s05r_review import`` folder.
        resolve: Turns a recorded (maybe relative) path into a filesystem path.

    Raises:
        ValueError: A link is missing, not found or unreadable.
    """
    review_path = resolve(onp_review) / "meta.json"
    review = _read(review_path, "labels meta.json inputs.onp_review")
    export_path, export = _next(review, review_path, ("inputs", "batches_meta"), resolve)
    preannotate_path, preannotate = _next(export, export_path, ("source", "meta"), resolve)
    return OnpMetas(review_path, review, export_path, export, preannotate_path, preannotate)
