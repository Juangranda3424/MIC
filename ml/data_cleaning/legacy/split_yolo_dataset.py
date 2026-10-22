"""Split YOLO-formatted frames into train/val/test directory structure.

Takes a directory of .jpg + .txt pairs (as produced by extract_frames.py +
coco_to_yolo.py) and creates the YOLO directory layout that train.py expects:
images/{train,val,test} and labels/{train,val,test}.

By default the split is performed GROUP BY VIDEO: all frames extracted from
the same source video go to the same split. Splitting individual frames at
random would leak near-duplicate frames (same person, scene and lighting)
from one video into both train and test, inflating every metric (data
leakage). Use --split-by frame only for debugging.

Also generates a data.yaml with a single class: 0 = weapon.

Usage:
    python ml/data_cleaning/legacy/split_yolo_dataset.py \
        --source ml/datasets/raw/frames \
        --output ml/datasets/processed/weapons_yolo \
        --train 0.70 --val 0.15 --test 0.15 \
        --overwrite
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SOURCE = PROJECT_ROOT / "ml/datasets/raw/frames"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/processed/weapons_yolo"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split-by",
        choices=("video", "frame"),
        default="video",
        help=(
            "Grouping strategy (default: video). 'video' keeps all frames "
            "of a source video in one split to avoid data leakage; 'frame' "
            "shuffles individual frames (debug only, metrics become biased)."
        ),
    )
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace output directory if it already exists.")
    return parser.parse_args()


# extract_frames.py names outputs "{video_prefix}_{frame:05d}.jpg"
FRAME_SUFFIX_RE = re.compile(r"_\d{5}$")


def video_group_key(image: Path) -> str:
    """Return the source-video id for an extracted frame.

    'PAH1_C1_P1_V1_HB_3_00001.jpg' -> 'PAH1_C1_P1_V1_HB_3'
    Falls back to the parent directory when the naming pattern does not match.
    """
    return FRAME_SUFFIX_RE.sub("", image.stem) or image.parent.name


def collect_pairs(source: Path) -> list[tuple[Path, Path]]:
    """Collect (image, label) pairs from source directory tree.

    Images are found recursively. Each image must have a matching .txt label
    file with the same stem.
    """
    images = [
        path for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    ]
    pairs: list[tuple[Path, Path]] = []
    missing_labels: list[str] = []

    for img in sorted(images):
        label = img.with_suffix(".txt")
        if label.exists():
            pairs.append((img, label))
        else:
            missing_labels.append(str(img))

    if missing_labels:
        print(f"WARNING: {len(missing_labels)} images without .txt label (skipped):")
        for p in missing_labels[:5]:
            print(f"  {p}")
        if len(missing_labels) > 5:
            print(f"  ... and {len(missing_labels) - 5} more")

    if not pairs:
        raise ValueError(f"No image+label pairs found in {source}")

    return pairs


def split_pairs(
    pairs: list[tuple[Path, Path]],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
    split_by: str = "video",
) -> dict[str, list[tuple[Path, Path]]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Ratios must sum to 1.0")

    if split_by == "frame":
        # Debug only: shuffles individual frames (leaks frames of the same
        # video across splits and biases every metric).
        shuffled = list(pairs)
        random.Random(seed).shuffle(shuffled)
        train_end = round(len(shuffled) * train_ratio)
        val_end = train_end + round(len(shuffled) * val_ratio)
        return {
            "train": shuffled[:train_end],
            "val": shuffled[train_end:val_end],
            "test": shuffled[val_end:],
        }

    # Split by source video: each video is an indivisible group so that no
    # near-duplicate frame of a seen video can reach val/test.
    groups: dict[str, list[tuple[Path, Path]]] = {}
    for img, label in pairs:
        groups.setdefault(video_group_key(img), []).append((img, label))

    video_ids = sorted(groups)
    random.Random(seed).shuffle(video_ids)

    total = len(pairs)
    targets = {
        "train": total * train_ratio,
        "val": total * val_ratio,
        "test": total * test_ratio,
    }
    splits: dict[str, list[tuple[Path, Path]]] = {"train": [], "val": [], "test": []}
    counts = {"train": 0, "val": 0, "test": 0}

    # Greedy fill: send each whole video to the split furthest below its
    # frame target, so ratios stay close while groups stay intact.
    for video_id in video_ids:
        target_split = max(
            ("train", "val", "test"),
            key=lambda s: targets[s] - counts[s],
        )
        group = groups[video_id]
        splits[target_split].extend(group)
        counts[target_split] += len(group)

    # Integrity check: no video may appear in more than one split.
    for split_name, split_list in splits.items():
        seen = {video_group_key(img) for img, _ in split_list}
        for other_name, other_list in splits.items():
            if other_name <= split_name:
                continue
            overlap = seen & {video_group_key(img) for img, _ in other_list}
            if overlap:
                raise RuntimeError(
                    f"Video leakage between {split_name} and {other_name}: "
                    f"{sorted(overlap)[:3]}"
                )

    return splits


def prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"Output {output} already has files. Use --overwrite to replace."
            )
        shutil.rmtree(output)
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_data_yaml(output: Path) -> None:
    # 'path: .' keeps the dataset portable (resolves relative to data.yaml
    # itself), so the same file works locally and on Google Drive/Colab.
    content = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: weapon\n"
    )
    (output / "data.yaml").write_text(content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()

    if not source.exists():
        raise FileNotFoundError(f"Source not found: {source}")

    print(f"Source: {source}")
    print(f"Output: {output}")
    print(f"Split: {args.train:.0%} train / {args.val:.0%} val / {args.test:.0%} test")
    print(f"Grouping: {args.split_by}")

    pairs = collect_pairs(source)
    print(f"Found {len(pairs)} image+label pairs")

    splits = split_pairs(
        pairs, args.train, args.val, args.test, args.seed, args.split_by
    )
    prepare_output(output, args.overwrite)

    total_positive = 0
    total_negative = 0

    for split_name, split_pairs_list in splits.items():
        positive = 0
        negative = 0
        videos: set[str] = set()

        for img, label in split_pairs_list:
            shutil.copy2(img, output / "images" / split_name / img.name)
            shutil.copy2(label, output / "labels" / split_name / label.name)
            videos.add(video_group_key(img))

            if label.stat().st_size > 0:
                positive += 1
            else:
                negative += 1

        total_positive += positive
        total_negative += negative
        print(
            f"  {split_name}: {len(split_pairs_list)} images "
            f"from {len(videos)} videos "
            f"({positive} with weapon, {negative} negatives)"
        )

    write_data_yaml(output)
    print(f"\nDataset created at: {output}")
    print(f"  Total with weapon: {total_positive}")
    print(f"  Total negatives: {total_negative}")
    print(f"data.yaml written with single class: 0 = weapon")


if __name__ == "__main__":
    main()