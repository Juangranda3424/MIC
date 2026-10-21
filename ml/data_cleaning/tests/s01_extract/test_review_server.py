"""Review server tests: atomic sample save, image lookup and one HTTP round trip on port 0."""

from __future__ import annotations

import csv
import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from ml.data_cleaning.s01_extract.adapters.calibration_io import read_sample, save_sample
from ml.data_cleaning.s01_extract.adapters.review_server import ReviewStore, make_server
from ml.data_cleaning.s01_extract.application.calibrate import SAMPLE_COLUMNS
from ml.data_cleaning.s01_extract.domain.errors import ExtractError

from .test_calibration import judged

# An extra column the server must carry through untouched.
COLUMNS = SAMPLE_COLUMNS + ["note"]


class ReviewFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.frames_dir = base / "frames"
        self.sample = base / "calibration" / "calibration_sample.csv"
        (base / "secret.jpg").write_bytes(b"secret")
        rows = [dict(judged(f"f{i}", ""), note=f"n{i}") for i in range(3)]
        rows[1]["judgment"] = "good"
        rows.append(dict(judged("evil", ""), rel_path="../secret.jpg", note=""))
        for row in rows[:3]:
            image = self.frames_dir / row["rel_path"]
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 4), (10, 20, 30)).save(image, "JPEG")
        save_sample(rows, self.sample, COLUMNS)
        self.store = ReviewStore(self.sample, self.frames_dir)

    def disk(self) -> list[dict]:
        with self.sample.open(newline="") as fh:
            return list(csv.DictReader(fh))


class ReviewStoreTest(ReviewFixture):
    def test_read_sample_keeps_columns(self):
        columns, rows = read_sample(self.sample)
        self.assertEqual(columns, COLUMNS)
        self.assertEqual(len(rows), 4)

    def test_set_judgment_saves_and_preserves_columns_and_order(self):
        self.assertEqual(self.store.set_judgment("f2", "dark; BLURRY"), "blurry;dark")
        rows = self.disk()
        self.assertEqual(list(rows[0]), COLUMNS)
        self.assertEqual([r["frame_id"] for r in rows], ["f0", "f1", "f2", "evil"])
        self.assertEqual([r["judgment"] for r in rows], ["", "good", "blurry;dark", ""])
        self.assertEqual(rows[2]["note"], "n2")
        self.assertEqual([p.name for p in self.sample.parent.iterdir()], [self.sample.name])

    def test_invalid_judgment_leaves_file_untouched(self):
        before = self.sample.read_bytes()
        with self.assertRaises(ExtractError):
            self.store.set_judgment("f0", "fuzzy")
        self.assertEqual(self.sample.read_bytes(), before)

    def test_image_path_only_inside_frames_dir(self):
        self.assertEqual(self.store.image_path("f0"),
                         (self.frames_dir / "v" / "f0.jpg").resolve())
        self.assertIsNone(self.store.image_path("evil"))
        self.assertIsNone(self.store.image_path("missing"))


class ReviewServerTest(ReviewFixture):
    def setUp(self):
        super().setUp()
        self.server = make_server(self.store, port=0)
        self.addCleanup(self.server.server_close)
        thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.shutdown)
        host, port = self.server.server_address[:2]
        self.assertEqual(host, "127.0.0.1")
        self.base = f"http://127.0.0.1:{port}"

    def get(self, path: str):
        return urllib.request.urlopen(self.base + path, timeout=5)

    def post(self, payload: dict):
        request = urllib.request.Request(self.base + "/api/judgment",
                                         data=json.dumps(payload).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=5)

    def status_of(self, call, *args) -> int:
        try:
            return call(*args).status
        except urllib.error.HTTPError as exc:
            return exc.code

    def test_round_trip(self):
        with self.get("/") as resp:
            self.assertIn("text/html", resp.headers["Content-Type"])
            self.assertIn(b"/api/frames", resp.read())
        with self.get("/api/frames") as resp:
            frames = json.load(resp)
        self.assertEqual(frames[:2], [{"frame_id": "f0", "judgment": ""},
                                      {"frame_id": "f1", "judgment": "good"}])
        self.assertNotIn("sharpness", frames[0])  # metrics hidden to avoid bias
        with self.post({"frame_id": "f0", "judgment": "Saturated"}) as resp:
            self.assertEqual(json.load(resp), {"frame_id": "f0", "judgment": "saturated"})
        self.assertEqual(self.disk()[0]["judgment"], "saturated")
        with self.get("/frames/f0") as resp:
            self.assertEqual(resp.headers["Content-Type"], "image/jpeg")
            self.assertTrue(resp.read().startswith(b"\xff\xd8"))

    def test_errors(self):
        self.assertEqual(self.status_of(self.post, {"frame_id": "f0", "judgment": "good;dark"}),
                         400)
        self.assertEqual(self.status_of(self.post, {"frame_id": "nope", "judgment": "good"}), 400)
        for path in ("/frames/..%2F..%2Fsecret.jpg", "/frames/../secret.jpg", "/frames/evil",
                     "/frames/missing", "/nothing"):
            with self.subTest(path=path):
                self.assertEqual(self.status_of(self.get, path), 404)
        self.assertEqual(self.disk()[0]["judgment"], "")


if __name__ == "__main__":
    unittest.main()
