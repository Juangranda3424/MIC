"""Tests for the alerts history endpoint (GET /api/alerts).

Run from GuardianCCTV/guardiancctv-backend:
    venv/bin/python -m unittest tests.test_alerts_history -v
"""

import unittest
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

import main
from controllers import alert_controller
from services import alert_service

DETECTED_AT = datetime(2026, 10, 26, 12, 0, tzinfo=timezone.utc)
ALERT = SimpleNamespace(id=1, camera_id=7, timestamp=DETECTED_AT, critical_level="High",
                        alert_status="pending", reviewer_user_id=None)
ROW = (ALERT, "Entrada", "Piso 1")
ALERT_JSON = {
    "id": 1,
    "camera_id": 7,
    "camera_name": "Entrada",
    "location": "Piso 1",
    "timestamp": "2026-10-26T12:00:00+00:00",
    "critical_level": "High",
    "alert_status": "pending",
    "frame_count": 0,
}

VALID_TOKEN = mock.AsyncMock(return_value=({"sub": "1"}, None))
INVALID_TOKEN = mock.AsyncMock(return_value=(None, "Token inválido"))


async def fake_db():
    yield object()


class ListAlertsServiceTest(unittest.IsolatedAsyncioTestCase):
    async def test_maps_rows_to_alert_dicts_and_passes_the_limit(self):
        db = object()
        with mock.patch.object(alert_service.alert_repository, "get_recent_alerts",
                               mock.AsyncMock(return_value=[ROW])) as repo, \
             mock.patch.object(alert_service.alert_frame_store, "count_frames", return_value=0):
            alerts = await alert_service.list_alerts(db, limit=20)

        repo.assert_awaited_once_with(db, 20)
        self.assertEqual(alerts, [ALERT_JSON])


class AlertsHistoryRouteTest(unittest.TestCase):
    def setUp(self):
        from core.database import get_db

        main.app.dependency_overrides[get_db] = fake_db
        self.addCleanup(main.app.dependency_overrides.clear)
        self.client = TestClient(main.app)

    def get(self, url, token_check=VALID_TOKEN, alerts=None):
        with mock.patch.object(alert_controller.jwt_service, "verificar_token", token_check), \
             mock.patch.object(alert_controller.alert_service, "list_alerts",
                               mock.AsyncMock(return_value=alerts or [])) as list_alerts:
            response = self.client.get(url, cookies={"access_token": "tok"})
        return response, list_alerts

    def test_returns_the_alerts_newest_first_from_the_service(self):
        response, list_alerts = self.get("/api/alerts", alerts=[ALERT_JSON])

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [ALERT_JSON])
        self.assertEqual(list_alerts.await_args.args[1], 100)

    def test_limit_query_parameter_is_forwarded(self):
        _, list_alerts = self.get("/api/alerts?limit=5")

        self.assertEqual(list_alerts.await_args.args[1], 5)

    def test_limit_out_of_range_is_rejected(self):
        for limit in (0, 501):
            response, list_alerts = self.get(f"/api/alerts?limit={limit}")

            self.assertEqual(response.status_code, 422)
            list_alerts.assert_not_awaited()

    def test_invalid_token_is_rejected_without_reading_alerts(self):
        response, list_alerts = self.get("/api/alerts", token_check=INVALID_TOKEN)

        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.json(), {"detail": "Token inválido"})
        list_alerts.assert_not_awaited()

    def test_database_error_returns_500(self):
        with mock.patch.object(alert_controller.jwt_service, "verificar_token", VALID_TOKEN), \
             mock.patch.object(alert_controller.alert_service, "list_alerts",
                               mock.AsyncMock(side_effect=RuntimeError("db down"))):
            response = self.client.get("/api/alerts", cookies={"access_token": "tok"})

        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json(), {"detail": "Error interno del servidor"})


if __name__ == "__main__":
    unittest.main()
