"""Tests for the alert frames retention policy (purge job, false alarm review, frame access by role).

Run from GuardianCCTV/guardiancctv-backend:
    venv/bin/python -m unittest tests.test_alert_retention -v
"""

import asyncio
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

# services va primero: agrega la raíz del repo al path para poder importar ml/.
from services import alert_frame_store, alert_retention, alert_service

import main
from controllers import alert_controller

NOW = datetime(2026, 11, 24, 12, 0, tzinfo=timezone.utc)
FRAMES = (b"jpeg-1", b"jpeg-2")
RETENTION_ENV = (
    "ALERT_FRAMES_RETENTION_PENDING_DAYS",
    "ALERT_FRAMES_RETENTION_CONFIRMED_DAYS",
    "ALERT_FRAMES_RETENTION_FALSE_ALARM_DAYS",
    "ALERT_FRAMES_PURGE_INTERVAL_MINUTES",
)


def without_retention_env():
    """Entorno sin las variables de retención, para probar los valores por defecto."""
    patcher = mock.patch.dict("os.environ")
    patcher.start()
    for name in RETENTION_ENV:
        alert_retention.os.environ.pop(name, None)
    return patcher


class RetentionSettingsTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(without_retention_env().stop)

    def test_defaults(self):
        self.assertEqual(alert_retention.retention_days(),
                         {"pending": 7, "confirmed": 30, "false_alarm": 0})
        self.assertEqual(alert_retention.purge_interval_seconds(), 3600)

    def test_env_overrides(self):
        with mock.patch.dict("os.environ", {
            "ALERT_FRAMES_RETENTION_PENDING_DAYS": "2",
            "ALERT_FRAMES_RETENTION_CONFIRMED_DAYS": "90",
            "ALERT_FRAMES_RETENTION_FALSE_ALARM_DAYS": "1",
            "ALERT_FRAMES_PURGE_INTERVAL_MINUTES": "15",
        }):
            self.assertEqual(alert_retention.retention_days(),
                             {"pending": 2, "confirmed": 90, "false_alarm": 1})
            self.assertEqual(alert_retention.purge_interval_seconds(), 900)


class PurgeExpiredFramesTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.addCleanup(without_retention_env().stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def alert(self, alert_id, status, age_days):
        alert_frame_store.save_frames(alert_id, FRAMES, self.base)
        return (alert_id, status, NOW - timedelta(days=age_days))

    async def purge(self, rows):
        with mock.patch.object(alert_retention.alert_repository, "get_alerts_by_ids",
                               mock.AsyncMock(return_value=rows)) as lookup:
            deleted = await alert_retention.purge_expired_frames(object(), now=NOW, base=self.base)
        return deleted, lookup

    async def test_folders_that_are_not_canonical_ids_do_not_break_the_purge(self):
        for name in ("²", "0012", "١٢"):
            (self.base / name).mkdir()
        rows = [self.alert(1, "pending", 8)]

        deleted, lookup = await self.purge(rows)

        self.assertEqual(deleted, [1])
        self.assertEqual(lookup.await_args.args[1], [1])
        for name in ("²", "0012", "١٢"):
            self.assertTrue((self.base / name).is_dir())

    async def test_alert_without_timestamp_never_keeps_frames_forever(self):
        alert_frame_store.save_frames(1, FRAMES, self.base)

        deleted, _ = await self.purge([(1, "pending", None)])

        self.assertEqual(deleted, [1])
        self.assertEqual(alert_frame_store.count_frames(1, self.base), 0)

    async def test_deletes_frames_older_than_the_retention_of_their_status(self):
        rows = [
            self.alert(1, "pending", 8),
            self.alert(2, "pending", 6),
            self.alert(3, "confirmed", 31),
            self.alert(4, "confirmed", 29),
            self.alert(5, "false_alarm", 0),
            self.alert(6, None, 8),
            self.alert(7, "unknown", 6),
        ]

        deleted, lookup = await self.purge(rows)

        self.assertEqual(sorted(deleted), [1, 3, 5, 6])
        self.assertEqual(sorted(lookup.await_args.args[1]), [1, 2, 3, 4, 5, 6, 7])
        for alert_id in (1, 3, 5, 6):
            self.assertFalse((self.base / str(alert_id)).exists())
        for alert_id in (2, 4, 7):
            self.assertEqual(alert_frame_store.count_frames(alert_id, self.base), 2)

    async def test_orphan_folders_are_deleted_and_unrelated_entries_kept(self):
        alert_frame_store.save_frames(99, FRAMES, self.base)
        (self.base / "notes").mkdir()
        (self.base / "readme.txt").write_text("x")
        rows = [self.alert(1, "pending", 1)]

        deleted, _ = await self.purge(rows)

        self.assertEqual(deleted, [99])
        self.assertFalse((self.base / "99").exists())
        self.assertTrue((self.base / "notes").is_dir())
        self.assertTrue((self.base / "readme.txt").is_file())
        self.assertEqual(alert_frame_store.count_frames(1, self.base), 2)

    async def test_retention_env_changes_what_expires(self):
        rows = [self.alert(1, "pending", 3), self.alert(2, "false_alarm", 0)]
        with mock.patch.dict("os.environ", {"ALERT_FRAMES_RETENTION_PENDING_DAYS": "2",
                                            "ALERT_FRAMES_RETENTION_FALSE_ALARM_DAYS": "1"}):
            deleted, _ = await self.purge(rows)

        self.assertEqual(deleted, [1])
        self.assertEqual(alert_frame_store.count_frames(2, self.base), 2)

    async def test_without_folders_the_database_is_not_queried(self):
        deleted, lookup = await self.purge([])

        self.assertEqual(deleted, [])
        lookup.assert_not_awaited()


class FakeSession:
    async def __aenter__(self):
        return object()

    async def __aexit__(self, *exc):
        return False


class PurgeLoopTest(unittest.IsolatedAsyncioTestCase):
    async def test_a_failing_run_is_logged_and_the_loop_keeps_going(self):
        calls = []
        done = asyncio.Event()

        async def purge(db):
            calls.append(db)
            if len(calls) == 1:
                raise RuntimeError("db down")
            done.set()
            return []

        with mock.patch.object(alert_retention, "purge_expired_frames", purge):
            task = asyncio.create_task(alert_retention.purge_loop(FakeSession, 0))
            await asyncio.wait_for(done.wait(), timeout=2)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task

        self.assertEqual(len(calls), 2)


class FalseAlarmReviewTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.addCleanup(without_retention_env().stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict("os.environ", {"ALERT_FRAMES_DIR": tmp.name})
        env.start()
        self.addCleanup(env.stop)
        alert_frame_store.save_frames(42, FRAMES)

    async def review(self, status):
        alert = SimpleNamespace(id=42, camera_id=7, timestamp=NOW, critical_level="High", alert_status=status)
        with mock.patch.object(alert_service.alert_repository, "update_alert_status",
                               mock.AsyncMock(return_value=(alert, "Entrada", "Piso 1"))):
            return await alert_service.review_alert(object(), 42, status, 5)

    async def test_false_alarm_deletes_the_frames_right_away(self):
        result = await self.review("false_alarm")

        self.assertEqual(result["frame_count"], 0)
        self.assertEqual(alert_frame_store.count_frames(42), 0)

    async def test_confirmed_keeps_the_frames(self):
        result = await self.review("confirmed")

        self.assertEqual(result["frame_count"], 2)
        self.assertEqual(alert_frame_store.count_frames(42), 2)

    async def test_false_alarm_keeps_frames_when_its_retention_is_not_zero(self):
        with mock.patch.dict("os.environ", {"ALERT_FRAMES_RETENTION_FALSE_ALARM_DAYS": "3"}):
            result = await self.review("false_alarm")

        self.assertEqual(result["frame_count"], 2)


async def fake_db():
    yield object()


def token(role_id):
    return mock.AsyncMock(return_value=({"sub": "5", "role_id": role_id}, None))


class FrameAccessByRoleTest(unittest.TestCase):
    def setUp(self):
        from core.database import get_db

        main.app.dependency_overrides[get_db] = fake_db
        self.addCleanup(main.app.dependency_overrides.clear)
        self.client = TestClient(main.app)

    def get(self, token_check):
        with mock.patch.object(alert_controller.jwt_service, "verificar_token", token_check), \
             mock.patch.object(alert_controller.alert_frame_store, "read_frame",
                               return_value=b"jpeg-1") as read:
            response = self.client.get("/api/alerts/42/frames/1", cookies={"access_token": "tok"})
        return response, read

    def test_admin_and_supervisor_can_see_frames(self):
        for role_id in (1, 2):
            response, read = self.get(token(role_id))

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, b"jpeg-1")
            read.assert_called_once_with(42, 1)

    def test_other_roles_get_403_without_reading_the_frame(self):
        for role_id in (3, None):
            response, read = self.get(token(role_id))

            self.assertEqual(response.status_code, 403)
            self.assertEqual(response.json(), {"detail": "No tiene permiso para ver los fotogramas"})
            read.assert_not_called()

    def test_invalid_token_is_still_401(self):
        response, read = self.get(mock.AsyncMock(return_value=(None, "Token inválido")))

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json(), {"detail": "Token inválido"})
        read.assert_not_called()


if __name__ == "__main__":
    unittest.main()
