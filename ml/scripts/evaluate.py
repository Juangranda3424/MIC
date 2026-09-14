"""Evalúa un modelo entrenado sobre el split test del dataset."""

from __future__ import annotations

import argparse
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=PROJECT_ROOT / "ml/experiments/weapons_detect_v1/weights/best.pt",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "ml/datasets/processed/weapons_yolo/data.yaml",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(f"No existe el modelo: {args.model}")
    if not args.data.is_file():
        raise FileNotFoundError(f"No existe el dataset: {args.data}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Instala las dependencias de ml/requirements.txt") from exc

    model = YOLO(str(args.model.resolve()))
    metrics = model.val(
        data=str(args.data.resolve()), split="test", imgsz=args.imgsz, device=args.device
    )
    print(f"mAP50: {metrics.box.map50:.6f}")
    print(f"mAP50-95: {metrics.box.map:.6f}")


if __name__ == "__main__":
    main()
