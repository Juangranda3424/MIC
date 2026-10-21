"""Local HTTP server for hand-review pages (judge items in the browser, autosave to a CSV).

Bound to 127.0.0.1 only. The handler is thin: it parses requests and maps
errors to status codes. What an item is, which images exist and how a
judgment is validated and saved belong to the ``ReviewStore`` of each stage.

Routes:
  GET  /                  the review page (one self-contained HTML file)
  GET  /api/items         ``store.items()`` as JSON
  GET  /images/<image_id> ``store.image_path(image_id)``, 404 when None
  POST /api/judgment      JSON object -> ``store.set_judgment(payload)`` as JSON;
                          a ValueError from the store is a 400
"""

from __future__ import annotations

import json
import mimetypes
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol
from urllib.parse import unquote, urlsplit

HOST = "127.0.0.1"
MAX_BODY = 4096  # a judgment payload is a few dozen bytes


class ReviewStore(Protocol):
    """What a stage provides to the review server."""

    def items(self) -> list[dict]:
        """Return the items to judge, in review order, as JSON-ready dicts."""

    def image_path(self, image_id: str) -> Path | None:
        """Return the image file for ``image_id``, or None when it must not be served."""

    def set_judgment(self, payload: dict) -> dict:
        """Validate and save one judgment; return what was stored.

        Raises:
            ValueError: Invalid payload or judgment (answered with 400).
        """


def resolve_inside(base: Path, rel_path: str) -> Path | None:
    """Return ``base / rel_path`` resolved when it is an existing file inside ``base``."""
    root = base.resolve()
    path = (root / rel_path).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        return None
    return path


def make_server(store: ReviewStore, page: Path, port: int = 8765,
                host: str = HOST) -> ThreadingHTTPServer:
    """Build (not start) the server for ``store`` and ``page``; ``port=0`` picks a free port.

    Raises:
        OSError: The port cannot be bound (e.g. already in use).
    """
    handler = type("BoundReviewHandler", (ReviewHandler,), {"store": store, "page": page})
    return ThreadingHTTPServer((host, port), handler)


class ReviewHandler(BaseHTTPRequestHandler):
    """Request handler; ``store`` and ``page`` are set on the subclass built by make_server."""

    store: ReviewStore
    page: Path

    def do_GET(self) -> None:  # noqa: N802 (http.server naming)
        path = urlsplit(self.path).path
        if path == "/":
            self._send(HTTPStatus.OK, self.page.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/items":
            self._json(HTTPStatus.OK, self.store.items())
        elif path.startswith("/images/"):
            image = self.store.image_path(unquote(path[len("/images/"):]))
            if image is None:
                self._json(HTTPStatus.NOT_FOUND, {"error": "image not found"})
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
                raise ValueError(f"request body must be 1..{MAX_BODY} bytes of JSON")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict):
                raise ValueError("body must be a JSON object")
            result = self.store.set_judgment(payload)
        except ValueError as exc:  # JSONDecodeError and stage errors are ValueErrors
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        self._json(HTTPStatus.OK, result)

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
