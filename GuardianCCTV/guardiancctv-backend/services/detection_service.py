"""Detección de armas + pose para los streams de las cámaras.

Variables de entorno (todas opcionales):
    WEAPON_MODEL_PATH  pesos del detector de armas
    POSE_MODEL_PATH    pesos del modelo de pose
    DETECTION_DEVICE   auto (por defecto), cpu, cuda, cuda:0...
    WEAPON_CONF        confianza mínima del detector de armas (0.35)
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.inference.drawing import draw_assessment, draw_people  # noqa: E402
from ml.inference.weapon_pose import Assessment, assess, extract_people, extract_weapons  # noqa: E402

DEFAULT_WEAPON_MODEL = REPO_ROOT / "ml/experiments/yolo26s_main_1280/weights/best.pt"
DEFAULT_POSE_MODEL = REPO_ROOT / "yolov8n-pose.pt"
DEFAULT_WEAPON_CONF = 0.35

# Clases del detector que se evalúan: 0 arma_de_fuego, 1 cuchillo.
WEAPON_CLASSES = (0, 1)


@dataclass(frozen=True)
class DetectionConfig:
    weapon_model: str
    pose_model: str
    device: str
    weapon_conf: float
    half: bool = False  # FP16, solo en GPU


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def load_config(env=None, cuda_available: bool | None = None) -> DetectionConfig:
    env = os.environ if env is None else env
    device = (env.get("DETECTION_DEVICE") or "auto").strip().lower()
    if cuda_available is None:
        cuda_available = _cuda_available()

    if device == "auto":
        device = "cuda" if cuda_available else "cpu"
    elif device.startswith("cuda") and not cuda_available:
        raise RuntimeError("DETECTION_DEVICE pide CUDA pero torch no la ve en este entorno.")

    return DetectionConfig(
        weapon_model=env.get("WEAPON_MODEL_PATH") or str(DEFAULT_WEAPON_MODEL),
        pose_model=env.get("POSE_MODEL_PATH") or str(DEFAULT_POSE_MODEL),
        device=device,
        weapon_conf=float(env.get("WEAPON_CONF") or DEFAULT_WEAPON_CONF),
        half=device.startswith("cuda"),
    )


class WeaponPoseDetector:
    """Analiza frames: detecta armas y, solo si hay alguna, corre la pose.

    Los modelos de YOLO no son seguros para compartir entre hilos, así que
    cada stream debe crear su propio detector.
    """

    def __init__(self, weapons_model, pose_model, device: str = "cpu",
                 weapon_conf: float = DEFAULT_WEAPON_CONF, classes=WEAPON_CLASSES,
                 half: bool = False):
        self.weapons_model = weapons_model
        self.pose_model = pose_model
        self.device = device
        self.weapon_conf = weapon_conf
        self.classes = tuple(classes)
        self.half = half

    @classmethod
    def from_config(cls, config: DetectionConfig) -> "WeaponPoseDetector":
        if not Path(config.weapon_model).is_file():
            raise FileNotFoundError(f"weapon model not found: {config.weapon_model}")
        if not Path(config.pose_model).is_file():
            raise FileNotFoundError(f"pose model not found: {config.pose_model}")

        import numpy as np
        from ultralytics import YOLO

        weapons = YOLO(config.weapon_model)
        pose = YOLO(config.pose_model)
        weapons.to(config.device)
        pose.to(config.device)

        # Warm-up: la primera inferencia en GPU es lenta (carga de kernels)
        dummy = np.zeros((360, 640, 3), dtype=np.uint8)
        weapons(dummy, device=config.device, half=config.half, verbose=False)
        pose(dummy, device=config.device, half=config.half, verbose=False)

        for name, m in (("weapons", weapons), ("pose", pose)):
            print(f"[detection] {name} en: {next(m.model.parameters()).device}")

        return cls(weapons, pose, device=config.device,
                   weapon_conf=config.weapon_conf, half=config.half)

    def analyze(self, frame) -> tuple[object, list[Assessment]]:
        """Devuelve el frame anotado y la evaluación de cada arma detectada."""
        result = self.weapons_model(
            frame, conf=self.weapon_conf, device=self.device,
            half=self.half, verbose=False,
        )[0]
        weapons = [w for w in extract_weapons(result) if w.cls in self.classes]
        if not weapons:
            return frame, []

        # La pose es lo más caro: solo se corre si hay algún arma en el frame.
        pose_result = self.pose_model(
            frame, device=self.device, half=self.half, verbose=False
        )[0]
        people = extract_people(pose_result)
        assessments = [assess(w, people) for w in weapons]

        draw_people(frame, people)
        for a in assessments:
            draw_assessment(frame, a, self.weapons_model.names)
        return frame, assessments


def create_detector() -> WeaponPoseDetector:
    import torch

    config = load_config()
    gpu = f" gpu={torch.cuda.get_device_name(0)}" if config.device.startswith("cuda") else ""
    print(f"[detection] torch={torch.__version__} device={config.device} half={config.half}{gpu}")
    return WeaponPoseDetector.from_config(config)