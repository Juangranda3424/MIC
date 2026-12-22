"""Tests for the weapon + pose detection service.

Run from GuardianCCTV/guardiancctv-backend:
    venv/bin/python -m unittest tests.test_detection_service -v
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from services import detection_service
from services.detection_service import DetectionConfig, WeaponPoseDetector, load_config

LEFT_WRIST = 9


class FakeModel:
    """Stands in for a YOLO model: returns a fixed result and records each call."""

    def __init__(self, result, names=None):
        self.result = result
        self.names = names or {}
        self.calls = []

    def __call__(self, frame, **kwargs):
        self.calls.append(kwargs)
        return [self.result]


def weapons_result(rows):
    rows = np.asarray(rows, dtype=float).reshape(-1, 6)
    boxes = SimpleNamespace(xyxy=rows[:, :4], conf=rows[:, 4], cls=rows[:, 5])
    return SimpleNamespace(boxes=boxes, obb=None)


def pose_result(wrist):
    """One 400 px tall person whose left wrist is at ``wrist``."""
    data = np.zeros((1, 17, 3))
    data[0, LEFT_WRIST] = (*wrist, 0.9)
    boxes = SimpleNamespace(xyxy=np.array([[0, 0, 100, 400]], dtype=float))
    return SimpleNamespace(keypoints=SimpleNamespace(data=data), boxes=boxes)


NAMES = {0: "arma_de_fuego", 1: "cuchillo", 2: "objeto_no_peligroso"}


def blank_frame():
    return np.zeros((360, 640, 3), dtype=np.uint8)


class LoadConfigTest(unittest.TestCase):
    def test_defaults_point_to_the_repository_models(self):
        config = load_config(env={}, cuda_available=False)

        self.assertEqual(config.weapon_model, str(detection_service.DEFAULT_WEAPON_MODEL))
        self.assertEqual(config.pose_model, str(detection_service.DEFAULT_POSE_MODEL))
        self.assertEqual(config.weapon_conf, 0.35)

    def test_auto_device_uses_cpu_without_cuda(self):
        self.assertEqual(load_config(env={}, cuda_available=False).device, "cpu")

    def test_auto_device_uses_cuda_when_available(self):
        self.assertEqual(load_config(env={"DETECTION_DEVICE": "auto"}, cuda_available=True).device, "cuda")

    def test_explicit_device_wins(self):
        self.assertEqual(load_config(env={"DETECTION_DEVICE": "cpu"}, cuda_available=True).device, "cpu")

    def test_reads_paths_and_confidence_from_env(self):
        env = {"WEAPON_MODEL_PATH": "w.pt", "POSE_MODEL_PATH": "p.pt", "WEAPON_CONF": "0.5"}

        config = load_config(env=env, cuda_available=False)

        self.assertEqual((config.weapon_model, config.pose_model, config.weapon_conf), ("w.pt", "p.pt", 0.5))


class FromConfigTest(unittest.TestCase):
    def test_missing_weapon_model_raises_a_clear_error(self):
        config = DetectionConfig("/nope/best.pt", "/nope/pose.pt", "cpu", 0.35)

        with self.assertRaisesRegex(FileNotFoundError, "weapon model not found: /nope/best.pt"):
            WeaponPoseDetector.from_config(config)

    def test_missing_pose_model_raises_a_clear_error(self):
        with tempfile.NamedTemporaryFile(suffix=".pt") as weights:
            config = DetectionConfig(weights.name, "/nope/pose.pt", "cpu", 0.35)

            with self.assertRaisesRegex(FileNotFoundError, "pose model not found: /nope/pose.pt"):
                WeaponPoseDetector.from_config(config)


class AnalyzeTest(unittest.TestCase):
    def test_frame_without_weapons_skips_the_pose_model(self):
        weapons = FakeModel(weapons_result([]), NAMES)
        pose = FakeModel(pose_result((150, 150)))

        frame, assessments = WeaponPoseDetector(weapons, pose).analyze(blank_frame())

        self.assertEqual(assessments, [])
        self.assertEqual(pose.calls, [])
        self.assertFalse(frame.any())

    def test_weapon_in_a_hand_is_high_risk_and_drawn(self):
        weapons = FakeModel(weapons_result([[100, 100, 200, 200, 0.6, 0]]), NAMES)
        pose = FakeModel(pose_result((150, 150)))

        frame, assessments = WeaponPoseDetector(weapons, pose).analyze(blank_frame())

        self.assertEqual(len(assessments), 1)
        self.assertTrue(assessments[0].held)
        self.assertEqual(assessments[0].risk.name, "HIGH")
        self.assertTrue(frame.any())

    def test_non_weapon_classes_are_ignored(self):
        weapons = FakeModel(weapons_result([[100, 100, 200, 200, 0.9, 2]]), NAMES)
        pose = FakeModel(pose_result((150, 150)))

        _, assessments = WeaponPoseDetector(weapons, pose).analyze(blank_frame())

        self.assertEqual(assessments, [])
        self.assertEqual(pose.calls, [])

    def test_models_run_with_the_configured_device_and_confidence(self):
        weapons = FakeModel(weapons_result([[100, 100, 200, 200, 0.6, 0]]), NAMES)
        pose = FakeModel(pose_result((150, 150)))

        WeaponPoseDetector(weapons, pose, device="cpu", weapon_conf=0.5).analyze(blank_frame())

        self.assertEqual(weapons.calls, [{"conf": 0.5, "device": "cpu", "half": False, "verbose": False}])
        self.assertEqual(pose.calls, [{"device": "cpu", "half": False, "verbose": False}])


if __name__ == "__main__":
    unittest.main()
