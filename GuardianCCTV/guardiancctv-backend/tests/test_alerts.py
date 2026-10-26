"""Tests for weapon alerts: trigger, broadcast, persistence and the stream reader.

Run from GuardianCCTV/guardiancctv-backend:
    venv/bin/python -m unittest tests.test_alerts -v
"""

import tempfile
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

# services va primero: agrega la raíz del repo al path para poder importar ml/.
from services import alert_service, websocket_service
from services.alert_service import AlertConnectionManager, AlertEvent, raise_alert
from services.alert_trigger import AlertTrigger, load_trigger_settings

from ml.inference.weapon_pose import Assessment, Risk, WeaponDetection


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class AlertTriggerTest(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.trigger = AlertTrigger(min_consecutive=3, cooldown_seconds=10, clock=self.clock)

    def test_fires_only_after_enough_consecutive_high_frames(self):
        self.assertEqual([self.trigger.update(True) for _ in range(3)], [False, False, True])

    def test_a_frame_without_high_risk_resets_the_count(self):
        results = [self.trigger.update(h) for h in (True, True, False, True, True)]

        self.assertEqual(results, [False] * 5)

    def test_cooldown_blocks_repeated_alerts(self):
        for _ in range(3):
            self.trigger.update(True)
        self.clock.now = 9.9

        self.assertEqual([self.trigger.update(True) for _ in range(5)], [False] * 5)

    def test_fires_again_once_the_cooldown_is_over(self):
        for _ in range(3):
            self.trigger.update(True)
        self.clock.now = 10.0

        self.assertEqual([self.trigger.update(True) for _ in range(3)], [False, False, True])

    def test_min_consecutive_of_one_fires_immediately(self):
        trigger = AlertTrigger(min_consecutive=1, cooldown_seconds=10, clock=self.clock)

        self.assertTrue(trigger.update(True))

    def test_settings_have_defaults_and_read_the_env(self):
        self.assertEqual(load_trigger_settings({}), (3, 10.0))
        self.assertEqual(
            load_trigger_settings({"ALERT_MIN_FRAMES": "5", "ALERT_COOLDOWN_SECONDS": "30"}), (5, 30.0)
        )


class FakeSocket:
    def __init__(self, fail=False):
        self.fail = fail
        self.accepted = False
        self.sent = []

    async def accept(self):
        self.accepted = True

    async def send_json(self, data):
        if self.fail:
            raise RuntimeError("connection closed")
        self.sent.append(data)


class AlertConnectionManagerTest(unittest.IsolatedAsyncioTestCase):
    async def test_broadcast_reaches_every_connected_client(self):
        manager, a, b = AlertConnectionManager(), FakeSocket(), FakeSocket()
        await manager.connect(a)
        await manager.connect(b)

        await manager.broadcast({"x": 1})

        self.assertTrue(a.accepted and b.accepted)
        self.assertEqual((a.sent, b.sent), ([{"x": 1}], [{"x": 1}]))

    async def test_a_broken_client_is_dropped_without_affecting_others(self):
        manager, broken, ok = AlertConnectionManager(), FakeSocket(fail=True), FakeSocket()
        await manager.connect(broken)
        await manager.connect(ok)

        await manager.broadcast({"x": 1})
        await manager.broadcast({"x": 2})

        self.assertEqual(ok.sent, [{"x": 1}, {"x": 2}])
        self.assertNotIn(broken, manager.connections)

    async def test_disconnected_clients_stop_receiving(self):
        manager, a = AlertConnectionManager(), FakeSocket()
        await manager.connect(a)
        manager.disconnect(a)

        await manager.broadcast({"x": 1})

        self.assertEqual(a.sent, [])


CAMERA = SimpleNamespace(id=7, camera_name="Entrada", location="Piso 1")
DETECTED_AT = datetime(2026, 10, 26, 12, 0, tzinfo=timezone.utc)
EVENT = AlertEvent(camera_id=7, weapon="arma_de_fuego", confidence=0.78, detected_at=DETECTED_AT)


class RaiseAlertTest(unittest.IsolatedAsyncioTestCase):
    async def test_persists_a_high_alert_and_broadcasts_it(self):
        saved = SimpleNamespace(id=42, timestamp=DETECTED_AT, critical_level="High", alert_status="pending")
        db = mock.AsyncMock()
        manager = AlertConnectionManager()
        client = FakeSocket()
        await manager.connect(client)

        with mock.patch.object(alert_service.alert_repository, "create_alert",
                               mock.AsyncMock(return_value=saved)) as create:
            await raise_alert(db, CAMERA, EVENT, manager)

        create.assert_awaited_once_with(db, 7, "High")
        self.assertEqual(client.sent, [{
            "id": 42,
            "camera_id": 7,
            "camera_name": "Entrada",
            "location": "Piso 1",
            "timestamp": "2026-10-26T12:00:00+00:00",
            "critical_level": "High",
            "alert_status": "pending",
            "weapon": "arma_de_fuego",
            "confidence": 0.78,
        }])

    async def test_a_database_error_still_notifies_the_clients(self):
        db = mock.AsyncMock()
        manager = AlertConnectionManager()
        client = FakeSocket()
        await manager.connect(client)

        with mock.patch.object(alert_service.alert_repository, "create_alert",
                               mock.AsyncMock(side_effect=RuntimeError("db down"))):
            await raise_alert(db, CAMERA, EVENT, manager)

        db.rollback.assert_awaited_once()
        self.assertEqual(len(client.sent), 1)
        self.assertIsNone(client.sent[0]["id"])
        self.assertEqual(client.sent[0]["timestamp"], "2026-10-26T12:00:00+00:00")
        self.assertEqual(client.sent[0]["alert_status"], "pending")


class FakeDetector:
    """Reports a HIGH-risk held weapon on every frame."""

    def __init__(self, risk=Risk.HIGH):
        self.risk = risk
        self.weapons_model = SimpleNamespace(names={0: "arma_de_fuego"})

    def analyze(self, frame):
        weapon = WeaponDetection(10, 10, 50, 50, 0.6, 0)
        return frame, [Assessment(weapon, held=True, confidence=0.78, risk=self.risk)]


def write_video(path: Path, frames: int) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25, (64, 48))
    for _ in range(frames):
        writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
    writer.release()


def run_reader(detector, trigger, frames=5):
    with tempfile.TemporaryDirectory() as tmp:
        video = Path(tmp) / "cam.mp4"
        write_video(video, frames)
        reader = websocket_service.LatestFrameReaderWithAI(str(video), detector, 7, trigger).start()
        reader.thread.join(timeout=10)
        reader.stop()
        return reader.pop_alerts()


class ReaderAlertsTest(unittest.TestCase):
    def test_sustained_high_risk_queues_one_alert(self):
        trigger = AlertTrigger(min_consecutive=3, cooldown_seconds=60)

        events = run_reader(FakeDetector(), trigger)

        self.assertEqual(len(events), 1)
        self.assertEqual((events[0].camera_id, events[0].weapon, events[0].confidence),
                         (7, "arma_de_fuego", 0.78))

    def test_medium_risk_never_queues_alerts(self):
        trigger = AlertTrigger(min_consecutive=1, cooldown_seconds=0)

        self.assertEqual(run_reader(FakeDetector(Risk.MEDIUM), trigger), [])


class StreamCameraAlertsTest(unittest.IsolatedAsyncioTestCase):
    async def test_alert_raised_on_the_last_frames_is_not_lost(self):
        trigger = AlertTrigger(min_consecutive=3, cooldown_seconds=60)
        websocket = mock.AsyncMock()
        db = object()
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "cam.mp4"
            write_video(video, 3)
            camera = SimpleNamespace(id=7, camera_name="Entrada", location="Piso 1", stream_url=str(video))
            with mock.patch.object(websocket_service.camera_repository, "get_camera_by_id",
                                   mock.AsyncMock(return_value=camera), create=True), \
                 mock.patch.object(websocket_service.detection_service, "create_detector",
                                   return_value=FakeDetector()), \
                 mock.patch.object(websocket_service.alert_trigger, "get_trigger", return_value=trigger), \
                 mock.patch.object(websocket_service.alert_service, "raise_alert",
                                   mock.AsyncMock()) as raise_alert_mock:
                await websocket_service.stream_camera(websocket, 7, db)

        raise_alert_mock.assert_awaited_once()
        self.assertEqual(raise_alert_mock.await_args.args[:2], (db, camera))


class AlertsSocketTest(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_token_closes_the_socket_with_policy_violation(self):
        from controllers import alert_controller

        websocket = mock.AsyncMock()
        with mock.patch.object(alert_controller.jwt_service, "verificar_token",
                               mock.AsyncMock(return_value=(None, "Token inválido"))):
            await alert_controller.alerts_socket_controller("bad", websocket)

        websocket.close.assert_awaited_once_with(code=1008)
        websocket.accept.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
