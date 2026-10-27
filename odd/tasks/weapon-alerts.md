# Weapon alerts (GuardianCCTV backend)

Persist HIGH-risk weapon detections from camera streams as alerts and push them to the frontend over WebSocket.
Builds on the weapon + pose pipeline (ml/inference) already wired into the camera stream.

## Specs

- S1 — "Guardar la alerta en la tabla `alerts`, con un *cooldown* para no registrar 25 alertas por segundo del mismo evento."
- S2 — "Avisar al frontend por el WebSocket de alertas que ya espera (`VITE_ENDPOINT_WS_ALERTAS`), para que aparezca en el \"Historial de Alertas\"." The frontend expects `VITE_ENDPOINT_WS_ALERTAS=/ws/alertas`.
- S3 — Only HIGH risk raises an alert, after it holds for a few consecutive analyzed frames (single-frame flickers are ignored); cooldown and frame count are configurable via `.env`.
- S4 — Use the existing `alerts` columns only (no schema migration): `critical_level="High"`, `alert_status` default.
- S5 — `/ws/alertas` requires the same JWT `token` query parameter as the camera stream.

## Tasks

- [x] T0 — Commit prerequisite pipeline work (ml/inference, scripts, backend detection service). Route: inline. Commits: 7ac42a8, ea9e278.
- [x] T1 — Alert trigger (consecutive HIGH frames + per-camera cooldown), alert repository, alert service (persist + broadcast), `/ws/alertas` route, stream wiring, tests, docs. S1-S5. Route: inline. Commit: 7c29fb5.
- [x] T2 — Verification (concurrency risk). S1-S5. Route: gentle-ai-verify unavailable -> inline review. Fix commit: see L5.

## Log

- L1 — User (2026-10-26): "si" — answering "¿Seguimos con las alertas?" after the proposal: "1. Guardar la alerta en la tabla `alerts`, con un *cooldown* para no registrar 25 alertas por segundo del mismo evento. 2. Avisar al frontend por el WebSocket de alertas que ya espera (`VITE_ENDPOINT_WS_ALERTAS`), para que aparezca en el \"Historial de Alertas\"."
- L2 — Decision: detection runs only while someone watches a camera stream (existing architecture); out of scope here, reported to the user.
- L3 — Slice boundaries: PR slice A = 7ac42a8 + ea9e278 (pipeline + stream detection, prerequisite); PR slice B = 7c29fb5 (alerts, concurrency risk, own commit).
- L4 — Evidence T1: 25 backend tests OK (tests.test_detection_service, tests.test_alerts); real /ws/alertas via TestClient: 1 client connected, 0 after close, bad/missing token -> close 1008. Postgres not running locally: real insert not exercised.
- L5 — gentle-ai-verify failed to start (pi exit 1, write errno -122 EDQUOT; disk 53% used, not retried). Inline concurrency review: AlertTrigger/get_trigger lock-guarded; queue.Queue hand-off thread-safe; AlertConnectionManager iterates a copy on one event loop; AsyncSession usable after rollback. Defect found: alerts queued right before the stream stopped were never drained (RED 5/5) -> drain in stream_camera finally (GREEN 5/5, 26 tests OK). Unproven: real Postgres insert; frontend consumer.
- L6 — Manual E2E by user (2026-10-26): uvicorn lacked WebSocket support (all /ws/* returned 404) -> requirements uvicorn[standard] (cadb9e2). Camera stream_url with a leading space failed to open (cv2 isOpened False); fixed by user re-entering it. Video file as camera: stream shown, exactly 1 row in alerts (camera_id 1, High, pending) for 72 HIGH frames -> persistence and cooldown confirmed against real Postgres.
