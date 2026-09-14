"""Convierte anotaciones Pascal VOC XML a un dataset YOLO de detección."""

from __future__ import annotations

import argparse
import random
import shutil
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = PROJECT_ROOT / "dataset_yolo/split-500"
DEFAULT_OUTPUT = PROJECT_ROOT / "ml/datasets/processed/weapons_yolo"
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CLASS_IDS = {"rifle": 0, "handgun": 1}
CLASS_NAMES = {0: "Rifle", 1: "Handgun"}


@dataclass(frozen=True)
class Sample:
    image: Path
    annotation: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    parser.add_argument("--test", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Reemplaza por completo el directorio de salida si ya contiene archivos.",
    )
    return parser.parse_args()


def collect_samples(source: Path) -> list[Sample]:
    images = {
        path.stem: path
        for path in source.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    }
    annotations = {path.stem: path for path in source.rglob("*.xml")}

    missing_xml = sorted(images.keys() - annotations.keys())
    missing_images = sorted(annotations.keys() - images.keys())
    if missing_xml or missing_images:
        raise ValueError(
            "El dataset no está completamente emparejado. "
            f"Imágenes sin XML: {missing_xml[:5]}; XML sin imagen: {missing_images[:5]}"
        )
    if not images:
        raise ValueError(f"No se encontraron imágenes en {source}")

    return [Sample(images[stem], annotations[stem]) for stem in sorted(images)]


def split_samples(
    samples: list[Sample], train_ratio: float, val_ratio: float, test_ratio: float, seed: int
) -> dict[str, list[Sample]]:
    if any(ratio < 0 for ratio in (train_ratio, val_ratio, test_ratio)):
        raise ValueError("Las proporciones no pueden ser negativas.")
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-9:
        raise ValueError("Las proporciones train, val y test deben sumar 1.0.")

    shuffled = list(samples)
    random.Random(seed).shuffle(shuffled)
    train_end = round(len(shuffled) * train_ratio)
    val_end = train_end + round(len(shuffled) * val_ratio)
    return {
        "train": shuffled[:train_end],
        "val": shuffled[train_end:val_end],
        "test": shuffled[val_end:],
    }


def voc_to_yolo(annotation: Path) -> tuple[list[str], Counter[str]]:
    root = ET.parse(annotation).getroot()
    try:
        width = float(root.findtext("size/width", "0"))
        height = float(root.findtext("size/height", "0"))
    except ValueError as exc:
        raise ValueError(f"Dimensiones inválidas en {annotation}") from exc
    if width <= 0 or height <= 0:
        raise ValueError(f"Dimensiones inválidas en {annotation}: {width}x{height}")

    labels: list[str] = []
    counts: Counter[str] = Counter()
    for obj in root.findall("object"):
        original_name = (obj.findtext("name") or "").strip()
        normalized_name = original_name.casefold()
        if normalized_name not in CLASS_IDS:
            raise ValueError(
                f"Clase desconocida '{original_name}' en {annotation}. "
                f"Clases permitidas: {list(CLASS_NAMES.values())}"
            )

        box = obj.find("bndbox")
        if box is None:
            raise ValueError(f"Objeto sin bndbox en {annotation}")
        try:
            xmin = float(box.findtext("xmin", "nan"))
            ymin = float(box.findtext("ymin", "nan"))
            xmax = float(box.findtext("xmax", "nan"))
            ymax = float(box.findtext("ymax", "nan"))
        except ValueError as exc:
            raise ValueError(f"Coordenadas inválidas en {annotation}") from exc

        if not (0 <= xmin < xmax <= width and 0 <= ymin < ymax <= height):
            raise ValueError(
                f"Caja fuera de rango en {annotation}: "
                f"({xmin}, {ymin}, {xmax}, {ymax}) para {width}x{height}"
            )

        x_center = ((xmin + xmax) / 2) / width
        y_center = ((ymin + ymax) / 2) / height
        box_width = (xmax - xmin) / width
        box_height = (ymax - ymin) / height
        labels.append(
            f"{CLASS_IDS[normalized_name]} {x_center:.6f} {y_center:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )
        counts[CLASS_NAMES[CLASS_IDS[normalized_name]]] += 1
    return labels, counts


def prepare_output(output: Path, overwrite: bool) -> None:
    if output.exists() and any(output.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"La salida {output} ya contiene archivos. Usa --overwrite para reemplazarla."
            )
        shutil.rmtree(output)
    for split in ("train", "val", "test"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)


def write_data_yaml(output: Path) -> None:
    # Se usa una ruta absoluta para que Ultralytics encuentre el dataset sin
    # depender del directorio desde el que se ejecuta train.py.
    content = (
        f"path: {output.resolve().as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: Rifle\n"
        "  1: Handgun\n"
    )
    (output / "data.yaml").write_text(content, encoding="utf-8")


def main() -> None:
    args = parse_args()
    source = args.source.resolve()
    output = args.output.resolve()
    if not source.exists():
        raise FileNotFoundError(f"No existe el dataset de origen: {source}")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError(
            "Los directorios de origen y salida no pueden contenerse entre sí."
        )

    samples = collect_samples(source)
    splits = split_samples(samples, args.train, args.val, args.test, args.seed)
    prepare_output(output, args.overwrite)

    total_counts: Counter[str] = Counter()
    for split_name, split_samples_list in splits.items():
        split_counts: Counter[str] = Counter()
        negatives = 0
        for sample in split_samples_list:
            labels, counts = voc_to_yolo(sample.annotation)
            shutil.copy2(sample.image, output / "images" / split_name / sample.image.name)
            label_path = output / "labels" / split_name / f"{sample.image.stem}.txt"
            label_path.write_text("\n".join(labels) + ("\n" if labels else ""), encoding="utf-8")
            split_counts.update(counts)
            negatives += int(not labels)
        total_counts.update(split_counts)
        print(
            f"{split_name}: {len(split_samples_list)} imágenes, "
            f"{sum(split_counts.values())} objetos, {negatives} negativas, "
            f"clases={dict(split_counts)}"
        )

    write_data_yaml(output)
    print(f"Dataset creado en: {output}")
    print(f"Objetos totales: {sum(total_counts.values())}, clases={dict(total_counts)}")


if __name__ == "__main__":
    main()
