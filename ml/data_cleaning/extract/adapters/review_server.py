"""Adapter: local HTTP server to judge the calibration sample in the browser.

Bound to 127.0.0.1 only. The handler is thin: it parses requests and maps
errors to status codes; judgment rules live in the domain/application layers.

Routes:
  GET  /                  the review page (review_page.html, inline CSS/JS)
  GET  /api/frames        [{frame_id, judgment}] in CSV order (no metrics)
  GET  /frames/<frame_id> the frame image, only for frames in the sample
  POST /api/judgment      {frame_id, judgment} -> saves the CSV, returns the stored value
"""

from __future__ import annotations

import json
import mimetypes
import threading
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..application.calibrate import review_frames, set_judgment
from ..domain.errors import ExtractError
from .calibration_io import read_sample, save_sample

PAGE = Path(__file__).with_name("review_page.html")
HOST = "127.0.0.1"
MAX_BODY = 4096  # a judgment payload is a few dozen bytes


class ReviewStore:
    """Sample CSV access for the server; writes are serialized with a lock.

    The CSV is re-read on every request so the file on disk stays the single
    source of truth.
    """

    def __init__(self, sample_path: Path, frames_dir: Path):
        self.sample_path = sample_path
        self.frames_dir = frames_dir.resolve()
        self._lock = threading.Lock()

    def frames(self) -> list[dict]:
        """Return ``[{frame_id, judgment}]`` in CSV order."""
        return review_frames(read_sample(self.sample_path)[1])

    def image_path(self, frame_id: str) -> Path | None:
        """Return the image of a sample frame, or None when unknown, missing or outside
        the frames dir."""
        rows = read_sample(self.sample_path)[1]
        rel = next((row["rel_path"] for row in rows if row["frame_id"] == frame_id), None)
        if rel is None:
            return None
        path = (self.frames_dir / rel).resolve()
        if not path.is_relative_to(self.frames_dir) or not path.is_file():
            return None
        return path

    def set_judgment(self, frame_id: object, judgment: object) -> str:
        """Validate, apply and save one judgment; return the stored value.

        Raises:
            ExtractError: Invalid payload, unknown frame or invalid judgment.
        """
        with self._lock:
            columns, rows = read_sample(self.sample_path)
            updated, value = set_judgment(rows, frame_id, judgment)
            save_sample(updated, self.sample_path, columns)
        return value


def make_server(store: ReviewStore, port: int = 8765, host: str = HOST) -> ThreadingHTTPServer:
    """Build (not start) the server; ``port=0`` picks a free port."""
    handler = type("BoundReviewHandler", (ReviewHandler,), {"store": store})
    return ThreadingHTTPServer((host, port), handler)


class ReviewHandler(BaseHTTPRequestHandler):
    """Request handler; ``store`` is set on the subclass built by ``make_server``."""

    store: ReviewStore

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        path = urlsplit(self.path).path
        if path == "/":
            self._send(HTTPStatus.OK, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/frames":
            self._json(HTTPStatus.OK, self.store.frames())
        elif path.startswith("/frames/"):
            image = self.store.image_path(unquote(path[len("/frames/"):]))
            if image is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "frame not found"})
            else:
                kind = mimetypes.guess_type(image.name)[0] or "application/octet-stream"
                self._send(HTTPStatus.OK, image.read_bytes(), kind, cache="private, max-age=3600")
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:  # noqa: N802
        if urlsplit(self.path).path != "/api/judgment":
            self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
            if not 0 < length <= MAX_BODY:
                raise ExtractError("request body must be 1..4096 bytes of JSON")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ExtractError("body must be a JSON object {frame_id, judgment}")
            frame_id = payload.get("frame_id")
            value = self.store.set_judgment(frame_id, payload.get("judgment"))
        except (ExtractError, ValueError) as exc:  # JSONDecodeError is a ValueError
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._json(HTTPStatus.OK, {"frame_id": frame_id, "judgment": value})

    def log_request(self, code="-", size="-") -> None:
        """Keep the console quiet: only failed requests are logged."""
        if str(int(code) if isinstance(code, int) else code).startswith(("4", "5")):
            super().log_request(code, size)

    def _json(self, status: HTTPStatus, body: object) -> None:
        self._send(status, json.dumps(body).encode(), "application/json")

    def _send(self, status: HTTPStatus, body: bytes, kind: str, cache: str = "no-store") -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)
