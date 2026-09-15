"""Exporta el mejor modelo a un formato apropiado para despliegue."""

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
        "--format",
        choices=("onnx", "torchscript", "openvino", "engine"),
        default="onnx",
    )
    parser.add_argument("--imgsz", type=int, default=640)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.is_file():
        raise FileNotFoundError(f"No existe el modelo: {args.model}")
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit("Instala las dependencias de ml/requirements.txt") from exc

    model = YOLO(str(args.model.resolve()))
    exported = model.export(format=args.format, imgsz=args.imgsz)
    print(f"Modelo exportado: {exported}")


if __name__ == "__main__":
    main()
