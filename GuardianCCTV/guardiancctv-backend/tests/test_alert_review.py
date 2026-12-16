"""Tests for reviewing alerts: frames kept at alert time, frame endpoint and status change.

Run from GuardianCCTV/guardiancctv-backend:
    venv/bin/python -m unittest tests.test_alert_review -v
"""

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

# services va primero: agrega la raíz del repo al path para poder importar ml/.
from services import alert_frame_store, alert_service, websocket_service
from services.alert_service import AlertConnectionManager, AlertEvent, raise_alert
from services.alert_trigger import AlertTrigger
from ml.inference.weapon_pose import Assessment, Risk, WeaponDetection

import main
from controllers import alert_controller

DETECTED_AT = datetime(2026, 10, 26, 12, 0, tzinfo=timezone.utc)
CAMERA = SimpleNamespace(id=7, camera_name="Entrada", location="Piso 1")
FRAMES = (b"jpeg-1", b"jpeg-2", b"jpeg-3")
VALID_TOKEN = mock.AsyncMock(return_value=({"sub": "5"}, None))
INVALID_TOKEN = mock.AsyncMock(return_value=(None, "Token inválido"))


def assessment(risk):
    weapon = WeaponDetection(10, 10, 50, 50, 0.6, 0)
    return [Assessment(weapon, held=True, confidence=0.78, risk=risk)]


def make_reader(trigger):
    """Reader whose camera never opens, so no thread runs; frames are fed by hand."""
    detector = SimpleNamespace(weapons_model=SimpleNamespace(names={0: "arma_de_fuego"}))
    return websocket_service.LatestFrameReaderWithAI("/nonexistent/cam.mp4", detector, 7, trigger, None)


class ReaderKeepsAlertFramesTest(unittest.TestCase):
    def test_alert_carries_the_frames_of_the_high_risk_streak(self):
        reader = make_reader(AlertTrigger(min_consecutive=3, cooldown_seconds=60))

        for jpeg in FRAMES:
            reader._check_alert(assessment(Risk.HIGH), jpeg)

        events = reader.pop_alerts()
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].frames, FRAMES)
        self.assertEqual((events[0].camera_id, events[0].weapon, events[0].confidence),
                         (7, "arma_de_fuego", 0.78))

    def test_a_frame_without_high_risk_drops_the_kept_frames(self):
        reader = make_reader(AlertTrigger(min_consecutive=3, cooldown_seconds=60))

        reader._check_alert(assessment(Risk.HIGH), b"old")
        reader._check_alert(assessment(Risk.MEDIUM), b"medium")
        for jpeg in FRAMES:
            reader._check_alert(assessment(Risk.HIGH), jpeg)

        self.assertEqual(reader.pop_alerts()[0].frames, FRAMES)

    def test_streak_restarts_after_firing_and_skips_unencoded_frames(self):
        clock = SimpleNamespace(t=0.0)
        reader = make_reader(AlertTrigger(min_consecutive=3, cooldown_seconds=10, clock=lambda: clock.t))

        for jpeg in FRAMES:
            reader._check_alert(assessment(Risk.HIGH), jpeg)
        reader._check_alert(assessment(Risk.HIGH), b"d")
        reader._check_alert(assessment(Risk.HIGH), None)
        clock.t = 11
        reader._check_alert(assessment(Risk.HIGH), b"f")

        self.assertEqual([e.frames for e in reader.pop_alerts()], [FRAMES, (b"d", b"f")])

    def test_medium_risk_never_queues_alerts(self):
        reader = make_reader(AlertTrigger(min_consecutive=1, cooldown_seconds=0))

        for jpeg in FRAMES:
            reader._check_alert(assessment(Risk.MEDIUM), jpeg)

        self.assertEqual(reader.pop_alerts(), [])


class FrameStoreTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def test_saves_frames_numbered_from_one_and_reads_them_back(self):
        alert_frame_store.save_frames(42, FRAMES, self.base)

        self.assertEqual(alert_frame_store.count_frames(42, self.base), 3)
        self.assertEqual(sorted(p.name for p in (self.base / "42").iterdir()), ["1.jpg", "2.jpg", "3.jpg"])
        self.assertEqual(alert_frame_store.read_frame(42, 2, self.base), b"jpeg-2")

    def test_missing_alert_or_frame_reads_as_none(self):
        alert_frame_store.save_frames(42, FRAMES, self.base)

        self.assertEqual(alert_frame_store.count_frames(99, self.base), 0)
        self.assertIsNone(alert_frame_store.read_frame(99, 1, self.base))
        self.assertIsNone(alert_frame_store.read_frame(42, 4, self.base))


class FakeSocket:
    def __init__(self):
        self.sent = []

    async def accept(self):
        pass

    async def send_json(self, payload):
        self.sent.append(payload)


class RaiseAlertStoresFramesTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        patcher = mock.patch.dict("os.environ", {"ALERT_FRAMES_DIR": tmp.name})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.base = Path(tmp.name)
        self.manager = AlertConnectionManager()
        self.client = FakeSocket()
        await self.manager.connect(self.client)
        self.event = AlertEvent(camera_id=7, weapon="arma_de_fuego", confidence=0.78,
                                detected_at=DETECTED_AT, frames=FRAMES)

    async def test_frames_are_saved_under_the_new_alert_id(self):
        saved = SimpleNamespace(id=42, timestamp=DETECTED_AT, critical_level="High", alert_status="pending")
        with mock.patch.object(alert_service.alert_repository, "create_alert",
                               mock.AsyncMock(return_value=saved)):
            await raise_alert(mock.AsyncMock(), CAMERA, self.event, self.manager)

        self.assertEqual(alert_frame_store.read_frame(42, 3, self.base), b"jpeg-3")
        self.assertEqual(self.client.sent[0]["frame_count"], 3)

    async def test_no_frames_are_saved_when_the_alert_is_not_stored(self):
        with mock.patch.object(alert_service.alert_repository, "create_alert",
                               mock.AsyncMock(side_effect=RuntimeError("db down"))):
            await raise_alert(mock.AsyncMock(), CAMERA, self.event, self.manager)

        self.assertEqual(list(self.base.iterdir()), [])
        self.assertEqual(self.client.sent[0]["frame_count"], 0)

    async def test_a_filesystem_error_still_broadcasts_with_zero_frames(self):
        blocker = self.base / "file"
        blocker.write_text("x")
        saved = SimpleNamespace(id=42, timestamp=DETECTED_AT, critical_level="High", alert_status="pending")
        with mock.patch.dict("os.environ", {"ALERT_FRAMES_DIR": str(blocker)}), \
             mock.patch.object(alert_service.alert_repository, "create_alert",
                               mock.AsyncMock(return_value=saved)):
            await raise_alert(mock.AsyncMock(), CAMERA, self.event, self.manager)

        self.assertEqual((self.client.sent[0]["id"], self.client.sent[0]["frame_count"]), (42, 0))


REVIEWED = {
    "id": 42,
    "camera_id": 7,
    "camera_name": "Entrada",
    "location": "Piso 1",
    "timestamp": "2026-10-26T12:00:00+00:00",
    "critical_level": "High",
    "alert_status": "confirmed",
    "frame_count": 3,
}


async def fake_db():
    yield object()


class RouteTestCase(unittest.TestCase):
    def setUp(self):
        from core.database import get_db

        main.app.dependency_overrides[get_db] = fake_db
        self.addCleanup(main.app.dependency_overrides.clear)
        self.client = TestClient(main.app)


class ReviewAlertServiceTest(unittest.IsolatedAsyncioTestCase):
    async def test_updates_status_and_reviewer_and_returns_the_alert(self):
        alert = SimpleNamespace(id=42, camera_id=7, timestamp=DETECTED_AT, critical_level="High",
                                alert_status="confirmed")
        db = object()
        with mock.patch.object(alert_service.alert_repository, "update_alert_status",
                               mock.AsyncMock(return_value=(alert, "Entrada", "Piso 1"))) as update, \
             mock.patch.object(alert_service.alert_frame_store, "count_frames", return_value=3):
            result = await alert_service.review_alert(db, 42, "confirmed", 5)

        update.assert_awaited_once_with(db, 42, "confirmed", 5)
        self.assertEqual(result, REVIEWED)

    async def test_unknown_alert_returns_none(self):
        with mock.patch.object(alert_service.alert_repository, "update_alert_status",
                               mock.AsyncMock(return_value=None)):
            self.assertIsNone(await alert_service.review_alert(object(), 99, "confirmed", 5))


class ReviewAlertRouteTest(RouteTestCase):
    def patch(self, body, token_check=VALID_TOKEN, result=REVIEWED):
        with mock.patch.object(alert_controller.jwt_service, "verificar_token", token_check), \
             mock.patch.object(alert_controller.alert_service, "review_alert",
                               mock.AsyncMock(return_value=result)) as review:
            response = self.client.patch("/api/alerts/42", json=body, cookies={"access_token": "tok"})
        return response, review

    def test_each_review_status_is_saved_with_the_logged_user_as_reviewer(self):
        for status in ("confirmed", "false_alarm"):
            response, review = self.patch({"alert_status": status})

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json(), REVIEWED)
            self.assertEqual(review.await_args.args[1:], (42, status, 5))

    def test_other_statuses_are_rejected(self):
        for status in ("pending", "resolved", ""):
            response, review = self.patch({"alert_status": status})

            self.assertEqual(response.status_code, 422)
            review.assert_not_awaited()

    def test_invalid_token_is_rejected_without_changing_the_alert(self):
        response, review = self.patch({"alert_status": "confirmed"}, token_check=INVALID_TOKEN)

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json(), {"detail": "Token inválido"})
        review.assert_not_awaited()

    def test_unknown_alert_returns_404(self):
        response, _ = self.patch({"alert_status": "confirmed"}, result=None)

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"detail": "Alerta no encontrada"})


class DeleteFramesTest(unittest.TestCase):
    def test_removes_only_the_frames_of_that_alert(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            alert_frame_store.save_frames(42, FRAMES, base)
            alert_frame_store.save_frames(43, FRAMES, base)

            alert_frame_store.delete_frames(42, base)
            alert_frame_store.delete_frames(99, base)  # sin fotogramas: no falla

            self.assertEqual(alert_frame_store.count_frames(42, base), 0)
            self.assertFalse((base / "42").exists())
            self.assertEqual(alert_frame_store.count_frames(43, base), 3)


class DeleteAlertServiceTest(unittest.IsolatedAsyncioTestCase):
    def alert(self, status):
        return SimpleNamespace(id=42, alert_status=status)

    async def run_delete(self, alert):
        db = mock.AsyncMock()
        db.delete = mock.AsyncMock()
        with mock.patch.object(alert_service.alert_repository, "get_alert",
                               mock.AsyncMock(return_value=alert)), \
             mock.patch.object(alert_service.alert_frame_store, "delete_frames") as delete_frames:
            result = await alert_service.delete_alert(db, 42)
        return result, db, delete_frames

    async def test_reviewed_alerts_are_deleted_with_their_frames(self):
        for status in ("confirmed", "false_alarm"):
            alert = self.alert(status)
            result, db, delete_frames = await self.run_delete(alert)

            self.assertEqual(result, alert_service.DELETED)
            db.delete.assert_awaited_once_with(alert)
            db.commit.assert_awaited_once()
            delete_frames.assert_called_once_with(42)

    async def test_unreviewed_alerts_are_kept_with_their_frames(self):
        for status in ("pending", None):
            result, db, delete_frames = await self.run_delete(self.alert(status))

            self.assertEqual(result, alert_service.PENDING)
            db.delete.assert_not_awaited()
            db.commit.assert_not_awaited()
            delete_frames.assert_not_called()

    async def test_a_failed_commit_rolls_back_and_keeps_the_frames(self):
        with tempfile.TemporaryDirectory() as tmp, \
             mock.patch.dict("os.environ", {"ALERT_FRAMES_DIR": tmp}):
            alert_frame_store.save_frames(42, FRAMES)
            db = mock.AsyncMock()
            db.delete = mock.AsyncMock()
            db.commit.side_effect = RuntimeError("db down")
            with mock.patch.object(alert_controller.jwt_service, "verificar_token_administrador",
                                   mock.AsyncMock(return_value=({"sub": "1"}, None))), \
                 mock.patch.object(alert_service.alert_repository, "get_alert",
                                   mock.AsyncMock(return_value=self.alert("confirmed"))):
                with self.assertRaises(alert_controller.HTTPException) as raised:
                    await alert_controller.delete_alert_controller(db, "tok", 42)

            self.assertEqual(raised.exception.status_code, 500)
            db.rollback.assert_awaited_once()
            self.assertEqual(alert_frame_store.count_frames(42), 3)

    async def test_unknown_alert_is_reported_as_not_found(self):
        result, db, delete_frames = await self.run_delete(None)

        self.assertEqual(result, alert_service.NOT_FOUND)
        db.delete.assert_not_awaited()
        delete_frames.assert_not_called()


ADMIN_TOKEN = mock.AsyncMock(return_value=({"sub": "1"}, None))
NOT_ADMIN = mock.AsyncMock(return_value=(None, "Usuario no tiene rol de administrador"))


class DeleteAlertRouteTest(RouteTestCase):
    def delete(self, admin_check=ADMIN_TOKEN, result="deleted"):
        with mock.patch.object(alert_controller.jwt_service, "verificar_token_administrador", admin_check), \
             mock.patch.object(alert_controller.alert_service, "delete_alert",
                               mock.AsyncMock(return_value=result)) as delete:
            response = self.client.delete("/api/alerts/42", cookies={"access_token": "tok"})
        return response, delete

    def test_admin_deletes_a_reviewed_alert(self):
        response, delete = self.delete()

        self.assertEqual(response.status_code, 204)
        self.assertEqual(response.content, b"")
        self.assertEqual(delete.await_args.args[1], 42)

    def test_pending_alert_cannot_be_deleted(self):
        response, _ = self.delete(result="pending")

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json(), {"detail": "No se puede borrar una alerta pendiente"})

    def test_unknown_alert_returns_404(self):
        response, _ = self.delete(result="not_found")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"detail": "Alerta no encontrada"})

    def test_non_admin_is_rejected_without_deleting(self):
        response, delete = self.delete(admin_check=NOT_ADMIN)

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json(), {"detail": "Usuario no tiene rol de administrador"})
        delete.assert_not_awaited()


SUPERVISOR_TOKEN = mock.AsyncMock(return_value=({"sub": "5", "role_id": 2}, None))


class AlertFrameRouteTest(RouteTestCase):
    def get(self, url, token_check=SUPERVISOR_TOKEN, frame=b"jpeg-2"):
        with mock.patch.object(alert_controller.jwt_service, "verificar_token", token_check), \
             mock.patch.object(alert_controller.alert_frame_store, "read_frame",
                               return_value=frame) as read:
            response = self.client.get(url, cookies={"access_token": "tok"})
        return response, read

    def test_returns_the_frame_as_jpeg(self):
        response, read = self.get("/api/alerts/42/frames/2")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "image/jpeg")
        self.assertEqual(response.content, b"jpeg-2")
        read.assert_called_once_with(42, 2)

    def test_missing_frame_returns_404(self):
        response, _ = self.get("/api/alerts/42/frames/9", frame=None)

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {"detail": "Fotograma no encontrado"})

    def test_frame_index_starts_at_one(self):
        response, read = self.get("/api/alerts/42/frames/0")

        self.assertEqual(response.status_code, 422)
        read.assert_not_called()

    def test_invalid_token_is_rejected_without_reading_frames(self):
        response, read = self.get("/api/alerts/42/frames/1", token_check=INVALID_TOKEN)

        self.assertEqual(response.status_code, 401)
        read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
