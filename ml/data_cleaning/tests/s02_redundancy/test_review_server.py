"""Review server tests: pair store, image lookup and one HTTP round trip on port 0."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from PIL import Image

from ml.data_cleaning.common.csv_io import write_rows_atomic
from ml.data_cleaning.s02_redundancy.adapters.review_server import PairReviewStore, make_server
from ml.data_cleaning.s02_redundancy.domain.errors import RedundancyError
from ml.data_cleaning.s02_redundancy.domain.review import REVIEW_COLUMNS

from .helpers import INDEX_COLUMNS, index_row, read_csv, write_csv

COLUMNS = REVIEW_COLUMNS + ["note"]  # an extra column the server must carry through


class ReviewFixture(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        base = Path(self._tmp.name)
        self.frames_dir = base / "frames"
        self.review = base / "redundancy_review.csv"
        (base / "secret.jpg").write_bytes(b"secret")
        index = [index_row(f"v1_f{i}", "v1", i) for i in range(4)]
        index.append(dict(index_row("evil", "v1", 9), rel_path="../secret.jpg"))
        write_csv(base / "frames_index.csv", INDEX_COLUMNS, index)
        for row in index[:4]:
            image = self.frames_dir / row["rel_path"]
            image.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (4, 4), (10, 20, 30)).save(image, "JPEG")
        rows = [
            {"pair_id": "p001", "frame_id": "v1_f0", "representative_frame_id": "v1_f1",
             "video_id": "v1", "split": "train", "judgment": "", "note": "n1"},
            {"pair_id": "p002", "frame_id": "v1_f2", "representative_frame_id": "evil",
             "video_id": "v1", "split": "val", "judgment": "same", "note": "n2"},
        ]
        write_rows_atomic(rows, self.review, COLUMNS)
        self.store = PairReviewStore(self.review, base / "frames_index.csv", self.frames_dir)


class PairReviewStoreTest(ReviewFixture):
    def test_set_judgment_saves_and_preserves_columns_and_order(self):
        result = self.store.set_judgment({"pair_id": "p001", "judgment": "Different"})
        self.assertEqual(result, {"pair_id": "p001", "judgment": "different"})
        rows = read_csv(self.review)
        self.assertEqual(list(rows[0]), COLUMNS)
        self.assertEqual([(r["pair_id"], r["judgment"], r["note"]) for r in rows],
                         [("p001", "different", "n1"), ("p002", "same", "n2")])
        self.assertEqual(sorted(p.name for p in self.review.parent.iterdir()),
                         ["frames", "frames_index.csv", "redundancy_review.csv", "secret.jpg"])

    def test_invalid_judgment_leaves_file_untouched(self):
        before = self.review.read_bytes()
        for payload in ({"pair_id": "p001", "judgment": "keep"},
                        {"pair_id": "p404", "judgment": "same"}, {"judgment": "same"}):
            with self.subTest(payload=payload), self.assertRaises(RedundancyError):
                self.store.set_judgment(payload)
        self.assertEqual(self.review.read_bytes(), before)

    def test_image_path_only_for_review_frames_inside_frames_dir(self):
        self.assertEqual(self.store.image_path("v1_f1"),
                         (self.frames_dir / "v1" / "v1_f1.jpg").resolve())
        self.assertIsNone(self.store.image_path("v1_f3"))  # in the index, not in the review
        self.assertIsNone(self.store.image_path("evil"))  # escapes the frames dir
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

    def post(self, payload: object):
        request = urllib.request.Request(self.base + "/api/judgment",
                                         data=json.dumps(payload).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=5)

    def status_of(self, call, *args) -> int:
        try:
            with call(*args) as resp:
                return resp.status
        except urllib.error.HTTPError as exc:
            return exc.code

    def test_round_trip(self):
        with self.get("/") as resp:
            self.assertIn("text/html", resp.headers["Content-Type"])
            self.assertIn(b"/api/items", resp.read())
        with self.get("/api/items") as resp:
            items = json.load(resp)
        self.assertEqual(items[0], {"pair_id": "p001", "frame_id": "v1_f0",
                                    "representative_frame_id": "v1_f1", "video_id": "v1",
                                    "judgment": ""})
        with self.post({"pair_id": "p001", "judgment": "same"}) as resp:
            self.assertEqual(json.load(resp), {"pair_id": "p001", "judgment": "same"})
        self.assertEqual(read_csv(self.review)[0]["judgment"], "same")
        for frame_id in ("v1_f0", "v1_f1"):
            with self.get(f"/images/{frame_id}") as resp:
                self.assertEqual(resp.headers["Content-Type"], "image/jpeg")
                self.assertTrue(resp.read().startswith(b"\xff\xd8"))

    def test_errors(self):
        for payload in ({"pair_id": "p001", "judgment": "maybe"}, ["p001"], "x"):
            with self.subTest(payload=payload):
                self.assertEqual(self.status_of(self.post, payload), 400)
        for path in ("/images/..%2F..%2Fsecret.jpg", "/images/../secret.jpg", "/images/evil",
                     "/images/v1_f3", "/images/missing", "/nothing"):
            with self.subTest(path=path):
                self.assertEqual(self.status_of(self.get, path), 404)
        self.assertEqual(read_csv(self.review)[0]["judgment"], "")


if __name__ == "__main__":
    unittest.main()
