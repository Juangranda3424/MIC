"""Tests for weapon alerts: trigger, broadcast, persistence and the stream reader.

Run from GuardianCCTV/guardiancctv-backend:
    venv/bin/python -m unittest tests.test_alerts -v
"""

import time
import unittest
from datetime import datetime, timezone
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
            "frame_count": 0,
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
        self.shapes = []  # shape of every analyzed frame

    def analyze(self, frame):
        self.shapes.append(frame.shape)
        time.sleep(0.05)  # the camera delivers its next frame meanwhile
        weapon = WeaponDetection(10, 10, 50, 50, 0.6, 0)
        return frame, [Assessment(weapon, held=True, confidence=0.78, risk=self.risk)]


class FakeCapture:
    """Camera that delivers each frame while the previous one is being analyzed, then ends.

    So no frame is skipped, and the stream is cut while the last frame still waits
    for the AI thread.
    """

    def __init__(self, detector, frames: int, size=(1080, 1920)):
        self.detector = detector
        self.frames = frames
        self.size = size
        self.delivered = 0

    def set(self, *args):
        return True

    def isOpened(self):
        return True

    def read(self):
        if self.delivered == self.frames:
            return False, None
        deadline = time.monotonic() + 5
        while len(self.detector.shapes) < self.delivered and time.monotonic() < deadline:
            time.sleep(0.001)
        self.delivered += 1
        return True, np.zeros((*self.size, 3), dtype=np.uint8)

    def release(self):
        pass


class StreamCameraTest(unittest.IsolatedAsyncioTestCase):
    async def stream(self, frames: int):
        """Runs a whole stream; returns (detector, websocket, raise_alert mock, db, camera)."""
        detector = FakeDetector()
        trigger = AlertTrigger(min_consecutive=3, cooldown_seconds=60)
        websocket = mock.AsyncMock()
        db = object()
        camera = SimpleNamespace(id=7, camera_name="Entrada", location="Piso 1", stream_url="rtsp://cam")
        with mock.patch.object(websocket_service.camera_repository, "get_camera_by_id",
                               mock.AsyncMock(return_value=camera), create=True), \
             mock.patch.object(websocket_service.detection_service, "create_detector",
                               return_value=detector), \
             mock.patch.object(websocket_service.cv2, "VideoCapture",
                               return_value=FakeCapture(detector, frames)), \
             mock.patch.object(websocket_service.alert_trigger, "get_trigger", return_value=trigger), \
             mock.patch.object(websocket_service.alert_service, "raise_alert",
                               mock.AsyncMock()) as raise_alert_mock:
            await websocket_service.stream_camera(websocket, 7, db)
        return detector, websocket, raise_alert_mock, db, camera

    async def test_alert_raised_on_the_last_frames_is_not_lost(self):
        _, _, raise_alert_mock, db, camera = await self.stream(frames=3)

        raise_alert_mock.assert_awaited_once()
        self.assertEqual(raise_alert_mock.await_args.args[:2], (db, camera))

    async def test_detector_gets_the_original_frame_and_the_client_a_small_one(self):
        detector, websocket, raise_alert_mock, _, _ = await self.stream(frames=6)

        self.assertEqual(set(detector.shapes), {(1080, 1920, 3)})
        sent = [call.args[0] for call in websocket.send_bytes.await_args_list]
        self.assertTrue(sent)
        saved = list(raise_alert_mock.await_args.args[2].frames)
        for jpeg in sent + saved:
            image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
            self.assertEqual(image.shape, (360, 640, 3))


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
