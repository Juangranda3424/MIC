"""Domain: leakage checks between train / val / test (pure, numpy only).

Statuses: ``pass``; ``warn`` (reported, never stops the stage); ``fail``
(blocking). The stage only reports: it never moves frames. A failure is fixed
upstream by reassigning whole groups in ``s00_split``, never single frames.

1. Group keys: a value of a blocking key (video, location) in more than one
   split fails; a warning key (subject, camera) warns.
2. Identical files: the same image sha256 in two splits fails.
3. Near-duplicates: cross-split frame pairs whose pHash differ by at most
   ``max_hamming`` bits warn, with the count per split pair and a seeded sample.
4. Class coverage: every detection class with boxes anywhere must have boxes
   in every split, else fail (unless the config sets
   ``require_class_coverage`` to false; a dataset with no box at all still fails).
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from ...common.categories import DETECTION_CLASSES
from ...common.splits import KNOWN_SPLITS
from .config import MaterializeConfig
from .selection import SelectedFrame

PASS, WARN, FAIL = "pass", "warn", "fail"
DEFAULT_CHUNK = 2048


@dataclass(frozen=True)
class CheckResult:
    """One check: id, status, one-line message and JSON-ready details."""

    id: str
    status: str
    message: str
    details: dict = field(default_factory=dict, hash=False)

    def to_dict(self) -> dict:
        return {"id": self.id, "status": self.status, "message": self.message,
                "details": self.details}


def _split_order(splits) -> list[str]:
    """Known splits in train/val/test order, then any other name sorted."""
    names = set(splits)
    return [s for s in KNOWN_SPLITS if s in names] + sorted(names - set(KNOWN_SPLITS))


def check_groups(frames: list[SelectedFrame], key: str, blocking: bool) -> CheckResult:
    """Report every non-blank value of ``key`` found in more than one split."""
    splits: dict[str, set[str]] = defaultdict(set)
    for frame in frames:
        value = frame.groups.get(key, "")
        if value:
            splits[value].add(frame.split)
    leaks = {value: _split_order(names) for value, names in sorted(splits.items())
             if len(names) > 1}
    if not leaks:
        return CheckResult(f"group:{key}", PASS, f"every {key} is in one split",
                           {"key": key, "blocking": blocking, "leaks": {}})
    status = FAIL if blocking else WARN
    listed = ", ".join(f"{v} ({'/'.join(s)})" for v, s in list(leaks.items())[:5])
    return CheckResult(f"group:{key}", status,
                       f"{len(leaks)} {key} value(s) in several splits: {listed}",
                       {"key": key, "blocking": blocking, "leaks": leaks})


def check_identical_files(frame_ids: list[str], splits: list[str],
                          sha256s: list[str]) -> CheckResult:
    """Fail when the same image bytes (sha256) appear in two different splits."""
    by_hash: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for frame_id, split, digest in zip(frame_ids, splits, sha256s):
        by_hash[digest].append((frame_id, split))
    collisions = [{"sha256": digest, "frames": [list(f) for f in members]}
                  for digest, members in by_hash.items()
                  if len({split for _, split in members}) > 1]
    if not collisions:
        return CheckResult("identical_files", PASS, "no identical image across splits",
                           {"collisions": []})
    return CheckResult("identical_files", FAIL,
                       f"{len(collisions)} identical image(s) in several splits",
                       {"collisions": collisions})


def _popcount(values: np.ndarray) -> np.ndarray:
    """Set bits per uint64 element."""
    return np.bitwise_count(values)


def cross_split_pairs(hashes, splits: list[str], max_hamming: int,
                      chunk: int = DEFAULT_CHUNK) -> dict[tuple[str, str], np.ndarray]:
    """Return, per split pair, the ``(i, j, hamming)`` rows with ``hamming <= max_hamming``.

    ``i`` indexes a frame of the first split and ``j`` one of the second (both
    positions in ``hashes``); rows are sorted by ``i`` then ``j``. Distances
    are computed with XOR + popcount on chunks of ``chunk`` rows, so memory
    stays at ``chunk x len(second split)`` 64-bit values.
    """
    values = np.asarray(hashes, dtype=np.uint64)
    labels = np.asarray(splits)
    result: dict[tuple[str, str], np.ndarray] = {}
    for first, second in combinations(_split_order([*KNOWN_SPLITS, *splits]), 2):
        idx_a = np.flatnonzero(labels == first)
        idx_b = np.flatnonzero(labels == second)
        found = [np.empty((0, 3), dtype=np.int64)]
        right = values[idx_b]
        for start in range(0, len(idx_a), max(1, chunk)):
            rows = idx_a[start:start + max(1, chunk)]
            dist = _popcount(values[rows][:, None] ^ right[None, :])
            hit_a, hit_b = np.nonzero(dist <= max_hamming)
            if len(hit_a):
                found.append(np.column_stack((rows[hit_a], idx_b[hit_b],
                                              dist[hit_a, hit_b])).astype(np.int64))
        result[(first, second)] = np.concatenate(found)
    return result


def check_near_duplicates(frame_ids: list[str], splits: list[str], hashes,
                          max_hamming: int, sample: int, seed: int) -> CheckResult:
    """Warn on cross-split pHash near-duplicates; count per split pair plus a seeded sample."""
    pairs = cross_split_pairs(hashes, splits, max_hamming)
    counts = {f"{a}/{b}": int(len(rows)) for (a, b), rows in pairs.items()}
    involved = {f"{a}/{b}": int(len(np.unique(rows[:, 0])) + len(np.unique(rows[:, 1])))
                for (a, b), rows in pairs.items()}
    every = np.concatenate([rows for rows in pairs.values()]) if pairs else np.empty((0, 3))
    rng = np.random.default_rng(seed)
    take = min(sample, len(every))
    picked = np.sort(rng.choice(len(every), size=take, replace=False)) if take else []
    listed = [{"frame_a": frame_ids[int(every[k, 0])], "split_a": splits[int(every[k, 0])],
               "frame_b": frame_ids[int(every[k, 1])], "split_b": splits[int(every[k, 1])],
               "hamming": int(every[k, 2])} for k in picked]
    details = {"max_hamming": max_hamming, "pairs": counts, "frames_involved": involved,
               "sample": listed}
    total = sum(counts.values())
    if not total:
        return CheckResult("near_duplicates", PASS,
                           f"no cross-split pair within {max_hamming} pHash bits", details)
    by_pair = ", ".join(f"{name} {n}" for name, n in counts.items())
    return CheckResult("near_duplicates", WARN,
                       f"{total} cross-split pair(s) within {max_hamming} pHash bits "
                       f"({by_pair})", details)


def check_class_coverage(frames: list[SelectedFrame],
                         splits: tuple[str, ...] = KNOWN_SPLITS,
                         required: bool = True) -> CheckResult:
    """Fail when a detection class with boxes somewhere has no box in some split.

    With ``required`` false the missing splits are only reported (status pass,
    ``details["required"]`` false); having no box anywhere still fails.
    """
    boxes: dict[str, Counter] = defaultdict(Counter)
    for frame in frames:
        for box in frame.boxes:
            boxes[box.class_name][frame.split] += 1
    table = {name: {s: boxes[name][s] for s in splits}
             for name in DETECTION_CLASSES if name in boxes}
    missing = {name: [s for s in splits if not counts[s]] for name, counts in table.items()}
    missing = {name: names for name, names in missing.items() if names}
    details = {"boxes": table, "missing": missing}
    if not table:
        return CheckResult("class_coverage", FAIL, "no box in any split", details)
    if missing:
        listed = ", ".join(f"{n} not in {'/'.join(s)}" for n, s in missing.items())
        if not required:
            return CheckResult("class_coverage", PASS, f"not required by the config: {listed}",
                               {**details, "required": False})
        return CheckResult("class_coverage", FAIL, listed, details)
    return CheckResult("class_coverage", PASS,
                       f"{', '.join(table)} in every split", details)


def split_counts(frames: list[SelectedFrame],
                 splits: tuple[str, ...] = KNOWN_SPLITS) -> dict:
    """Images, label states and boxes per class, per split."""
    counts = {s: {"images": 0, "positive": 0, "empty": 0, "negative": 0, "boxes": {}}
              for s in splits}
    for frame in frames:
        entry = counts.setdefault(frame.split, {"images": 0, "positive": 0, "empty": 0,
                                                "negative": 0, "boxes": {}})
        entry["images"] += 1
        entry[frame.label_state] = entry.get(frame.label_state, 0) + 1
        for box in frame.boxes:
            entry["boxes"][box.class_name] = entry["boxes"].get(box.class_name, 0) + 1
    return counts


def run_checks(frames: list[SelectedFrame], sha256s: list[str], phashes,
               config: MaterializeConfig) -> list[CheckResult]:
    """Run every check; ``sha256s`` and ``phashes`` are aligned with ``frames``."""
    ids = [f.frame_id for f in frames]
    splits = [f.split for f in frames]
    results = [check_groups(frames, key, blocking=True) for key in config.blocking_group_keys]
    results += [check_groups(frames, key, blocking=False) for key in config.warning_group_keys]
    results.append(check_identical_files(ids, splits, sha256s))
    results.append(check_near_duplicates(ids, splits, phashes,
                                         config.near_duplicate_max_hamming,
                                         config.near_duplicate_sample, config.seed))
    results.append(check_class_coverage(frames, required=config.require_class_coverage))
    return results


def blocking_failed(results: list[CheckResult]) -> bool:
    """True when any check failed (a blocking condition)."""
    return any(r.status == FAIL for r in results)


def overall_status(results: list[CheckResult]) -> str:
    """``fail`` if any check failed, else ``warn`` if any warned, else ``pass``."""
    statuses = {r.status for r in results}
    return FAIL if FAIL in statuses else WARN if WARN in statuses else PASS
