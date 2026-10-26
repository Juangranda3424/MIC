"""Detección de armas + pose para los streams de las cámaras.

Usa la lógica compartida de ml/inference (en la raíz del repositorio) para
decidir si un arma está empuñada y con qué nivel de riesgo.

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

# Raíz del repositorio MIC, donde vive el paquete ml/.
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.inference.drawing import draw_assessment, draw_people  # noqa: E402
from ml.inference.weapon_pose import Assessment, assess, extract_people, extract_weapons  # noqa: E402

DEFAULT_WEAPON_MODEL = REPO_ROOT / "ml/experiments/exp_yolo26n_v2-3/weights/best.pt"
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


def _cuda_available() -> bool:
    import torch

    return torch.cuda.is_available()


def load_config(env=None, cuda_available: bool | None = None) -> DetectionConfig:
    """Lee la configuración del entorno; ``auto`` elige GPU solo si hay CUDA."""
    env = os.environ if env is None else env
    device = env.get("DETECTION_DEVICE", "auto") or "auto"
    if device == "auto":
        if cuda_available is None:
            cuda_available = _cuda_available()
        device = "cuda" if cuda_available else "cpu"

    return DetectionConfig(
        weapon_model=env.get("WEAPON_MODEL_PATH") or str(DEFAULT_WEAPON_MODEL),
        pose_model=env.get("POSE_MODEL_PATH") or str(DEFAULT_POSE_MODEL),
        device=device,
        weapon_conf=float(env.get("WEAPON_CONF") or DEFAULT_WEAPON_CONF),
    )


class WeaponPoseDetector:
    """Analiza frames: detecta armas y, solo si hay alguna, corre la pose.

    Los modelos de YOLO no son seguros para compartir entre hilos, así que
    cada stream debe crear su propio detector.
    """

    def __init__(self, weapons_model, pose_model, device: str = "cpu",
                 weapon_conf: float = DEFAULT_WEAPON_CONF, classes=WEAPON_CLASSES):
        self.weapons_model = weapons_model
        self.pose_model = pose_model
        self.device = device
        self.weapon_conf = weapon_conf
        self.classes = tuple(classes)

    @classmethod
    def from_config(cls, config: DetectionConfig) -> "WeaponPoseDetector":
        """Carga los modelos; falla con un mensaje claro si falta algún archivo."""
        if not Path(config.weapon_model).is_file():
            raise FileNotFoundError(f"weapon model not found: {config.weapon_model}")
        if not Path(config.pose_model).is_file():
            raise FileNotFoundError(f"pose model not found: {config.pose_model}")

        from ultralytics import YOLO

        return cls(YOLO(config.weapon_model), YOLO(config.pose_model),
                   device=config.device, weapon_conf=config.weapon_conf)

    def analyze(self, frame) -> tuple[object, list[Assessment]]:
        """Devuelve el frame anotado y la evaluación de cada arma detectada."""
        result = self.weapons_model(frame, conf=self.weapon_conf, device=self.device, verbose=False)[0]
        weapons = [w for w in extract_weapons(result) if w.cls in self.classes]
        if not weapons:
            return frame, []

        # La pose es lo más caro: solo se corre si hay algún arma en el frame.
        pose_result = self.pose_model(frame, device=self.device, verbose=False)[0]
        people = extract_people(pose_result)
        assessments = [assess(w, people) for w in weapons]

        draw_people(frame, people)
        for a in assessments:
            draw_assessment(frame, a, self.weapons_model.names)
        return frame, assessments


def create_detector() -> WeaponPoseDetector:
    """Crea un detector con la configuración del entorno."""
    config = load_config()
    print(f"[detection] weapons={config.weapon_model} pose={config.pose_model} device={config.device}")
    return WeaponPoseDetector.from_config(config)
