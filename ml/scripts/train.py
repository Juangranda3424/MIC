"""Entrena un detector YOLO para las clases Rifle y Handgun."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "ml/configs/train.yaml"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--model", help="Sobrescribe el modelo definido en el YAML.")
    parser.add_argument("--data", help="Sobrescribe el data.yaml definido en el YAML.")
    parser.add_argument("--epochs", type=int, help="Sobrescribe el número de épocas.")
    parser.add_argument("--device", help="Ejemplos: 0, 0,1, cpu o mps.")
    parser.add_argument("--name", help="Nombre del experimento.")
    return parser.parse_args()


def resolve_local_path(value: str) -> str:
    """Resuelve rutas del proyecto y conserva nombres descargables como yolov8n.pt."""
    path = Path(value)
    if path.is_absolute():
        return str(path)
    project_path = PROJECT_ROOT / path
    return str(project_path) if project_path.exists() else value


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"No existe la configuración: {path}")
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream) or {}
    if not isinstance(config, dict):
        raise ValueError("La configuración de entrenamiento debe ser un objeto YAML.")
    return config


def main() -> None:
    args = parse_args()
    config = load_config(args.config.resolve())

    overrides = {
        "model": args.model,
        "data": args.data,
        "epochs": args.epochs,
        "device": args.device,
        "name": args.name,
    }
    config.update({key: value for key, value in overrides.items() if value is not None})

    model_source = resolve_local_path(str(config.pop("model", "yolov8n.pt")))
    if "data" not in config:
        raise ValueError("Falta la propiedad 'data' en la configuración.")

    config["data"] = resolve_local_path(str(config["data"]))
    if "project" in config:
        config["project"] = str((PROJECT_ROOT / str(config["project"])).resolve())

    data_path = Path(config["data"])
    if not data_path.exists():
        raise FileNotFoundError(
            f"No existe el dataset configurado: {data_path}. "
            "Ejecuta primero convert_voc_to_yolo.py."
        )

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics no está instalado. Ejecuta: "
            "pip install -r ml/requirements.txt"
        ) from exc

    model = YOLO(model_source)
    model.train(**config)


if __name__ == "__main__":
    main()
