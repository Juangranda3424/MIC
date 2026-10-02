"""Split YOLO-formatted frames into train/val/test directory structure.

Takes a directory of .jpg + .txt pairs (as produced by extract_frames.py +
coco_to_yolo.py) and creates the YOLO directory layout that train.py expects:
images/{train,val,test} and labels/{train,val,test}.

Also generates a data.yaml with a single class: 0 = weapon.

Usage:
    python ml/scripts/split_yolo_dataset.py \
        --source ml/datasets/raw/frames \
        --output ml/datasets/processed/weapons_yolo \
        --train 0.70 --val 0.15 --test 0.15 \
        --overwrite
"""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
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
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace output directory if it already exists.")
    return parser.parse_args()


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
) -> dict[str, list[tuple[Path, Path]]]:
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Ratios must sum to 1.0")

    shuffled = list(pairs)
    random.Random(seed).shuffle(shuffled)

    train_end = round(len(shuffled) * train_ratio)
    val_end = train_end + round(len(shuffled) * val_ratio)

    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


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
    content = (
        f"path: {output.resolve().as_posix()}\n"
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

    pairs = collect_pairs(source)
    print(f"Found {len(pairs)} image+label pairs")

    splits = split_pairs(pairs, args.train, args.val, args.test, args.seed)
    prepare_output(output, args.overwrite)

    total_positive = 0
    total_negative = 0

    for split_name, split_pairs_list in splits.items():
        positive = 0
        negative = 0

        for img, label in split_pairs_list:
            shutil.copy2(img, output / "images" / split_name / img.name)
            shutil.copy2(label, output / "labels" / split_name / label.name)

            if label.stat().st_size > 0:
                positive += 1
            else:
                negative += 1

        total_positive += positive
        total_negative += negative
        print(
            f"  {split_name}: {len(split_pairs_list)} images "
            f"({positive} with weapon, {negative} negatives)"
        )

    write_data_yaml(output)
    print(f"\nDataset created at: {output}")
    print(f"  Total with weapon: {total_positive}")
    print(f"  Total negatives: {total_negative}")
    print(f"data.yaml written with single class: 0 = weapon")


if __name__ == "__main__":
    main()