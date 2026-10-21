"""Valida la estructura y las etiquetas de un dataset YOLO de detección."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATASET = PROJECT_ROOT / "ml/datasets/processed/weapons_yolo"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    return parser.parse_args()


def load_class_names(dataset: Path) -> dict[int, str]:
    """Lee las clases desde data.yaml (fuente única de verdad)."""
    yaml_path = dataset / "data.yaml"
    config = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    names = config.get("names")
    if isinstance(names, list):
        class_names = {index: str(name) for index, name in enumerate(names)}
    elif isinstance(names, dict):
        class_names = {int(index): str(name) for index, name in names.items()}
    else:
        raise ValueError(f"{yaml_path}: falta el campo 'names' con las clases")
    if not class_names:
        raise ValueError(f"{yaml_path}: 'names' está vacío")
    return class_names


def validate_label(path: Path, class_names: dict[int, str]) -> Counter[int]:
    counts: Counter[int] = Counter()
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{path}:{line_number}: se esperaban 5 valores, hay {len(parts)}")
        try:
            class_id = int(parts[0])
            coordinates = [float(value) for value in parts[1:]]
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number}: valores no numéricos") from exc
        if class_id not in class_names:
            raise ValueError(f"{path}:{line_number}: clase desconocida {class_id}")
        if not all(0.0 <= value <= 1.0 for value in coordinates):
            raise ValueError(f"{path}:{line_number}: coordenadas fuera del rango [0, 1]")
        if coordinates[2] <= 0 or coordinates[3] <= 0:
            raise ValueError(f"{path}:{line_number}: ancho o alto igual a cero")
        counts[class_id] += 1
    return counts


def main() -> None:
    args = parse_args()
    dataset = args.dataset.resolve()
    if not (dataset / "data.yaml").is_file():
        raise FileNotFoundError(f"No existe {dataset / 'data.yaml'}")
    class_names = load_class_names(dataset)

    total_images = 0
    total_negatives = 0
    total_counts: Counter[int] = Counter()
    for split in ("train", "val", "test"):
        image_dir = dataset / "images" / split
        label_dir = dataset / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"Falta images/{split} o labels/{split}")

        images = {
            path.stem: path
            for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        }
        labels = {path.stem: path for path in label_dir.glob("*.txt")}
        if images.keys() != labels.keys():
            raise ValueError(
                f"{split}: imágenes sin etiqueta={sorted(images.keys() - labels.keys())[:5]}, "
                f"etiquetas sin imagen={sorted(labels.keys() - images.keys())[:5]}"
            )

        split_counts: Counter[int] = Counter()
        negatives = 0
        for label in labels.values():
            counts = validate_label(label, class_names)
            split_counts.update(counts)
            negatives += int(not counts)
        total_images += len(images)
        total_negatives += negatives
        total_counts.update(split_counts)
        readable = {class_names[key]: value for key, value in sorted(split_counts.items())}
        print(
            f"{split}: {len(images)} imágenes, {sum(split_counts.values())} objetos, "
            f"{negatives} negativas, clases={readable}"
        )

    readable_total = {class_names[key]: value for key, value in sorted(total_counts.items())}
    print(
        f"Dataset válido: {total_images} imágenes, {sum(total_counts.values())} objetos, "
        f"{total_negatives} negativas, clases={readable_total}"
    )


if __name__ == "__main__":
    main()
