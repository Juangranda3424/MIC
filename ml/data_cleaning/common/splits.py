"""Split names written by ``s00_split`` and the comma-list parser used by review tools.

Review and calibration samples come from train + val by default: the test set
must not tune anything.
"""

from __future__ import annotations

KNOWN_SPLITS = ("train", "val", "test")
TUNING_SPLITS = ("train", "val")


def parse_splits(text: str) -> tuple[str, ...]:
    """Parse a comma list of split names (trimmed, lowercased, duplicates dropped).

    Raises:
        ValueError: The list is empty or names an unknown split.
    """
    splits: list[str] = []
    for part in text.split(","):
        name = part.strip().lower()
        if name and name not in splits:
            splits.append(name)
    unknown = [name for name in splits if name not in KNOWN_SPLITS]
    if not splits or unknown:
        raise ValueError(f"invalid splits {text!r}: use a comma list of "
                         f"{', '.join(KNOWN_SPLITS)}"
                         + (f" (unknown: {', '.join(unknown)})" if unknown else ""))
    return tuple(splits)
