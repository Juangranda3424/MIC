"""CLI and adapter tests: edge density, HTML report, output files and exit codes."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import numpy as np
from PIL import Image

from ml.data_cleaning.s07_quality.adapters.html_report import render_report
from ml.data_cleaning.s07_quality.adapters.image_metrics import edge_density
from ml.data_cleaning.s07_quality.cli import default_output_dir, main

from .helpers import Dataset


class EdgeDensityTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.base = Path(self._tmp.name)

    def save(self, pixels: np.ndarray) -> Path:
        path = self.base / f"img{len(list(self.base.iterdir()))}.jpg"
        Image.fromarray(pixels.astype(np.uint8), "L").save(path, quality=100)
        return path

    def test_flat_image_has_no_edges(self):
        self.assertEqual(edge_density(self.save(np.full((40, 40), 128)), 40.0, 320), 0.0)

    def test_one_edge_and_checkerboard(self):
        half = np.zeros((40, 40))
        half[:, 20:] = 255
        one_edge = edge_density(self.save(half), 40.0, 320)
        self.assertGreater(one_edge, 0.0)
        self.assertLess(one_edge, 0.2)
        board = (np.indices((40, 40)).sum(axis=0) // 4 % 2) * 255
        self.assertGreater(edge_density(self.save(board), 40.0, 320), one_edge)

    def test_unreadable_file_raises(self):
        path = self.base / "bad.jpg"
        path.write_bytes(b"not an image")
        with self.assertRaises((OSError, ValueError)):
            edge_density(path, 40.0, 320)


class CliTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.data = Dataset(Path(self._tmp.name))
        self.out = Path(self._tmp.name) / "reports"

    def run_cli(self, *extra: str, redundancy: bool = True) -> tuple[int, str, str]:
        d = self.data
        argv = ["--manifest", str(d.manifest), "--assignment", str(d.assignment),
                "--index", str(d.index), "--frames-dir", str(d.frames_dir),
                "--labels-dir", str(d.labels_dir), "--extract-config", str(d.extract_config),
                "--output-dir", str(self.out), *extra]
        if redundancy:
            argv += ["--redundancy", str(d.redundancy)]
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_writes_metrics_and_report(self):
        code, out, err = self.run_cli("--image-metrics")
        self.assertEqual(code, 0, err)
        metrics = json.loads((self.out / "metrics.json").read_text())
        for key in ("schema_version", "inputs", "counts", "coverage", "sufficiency",
                    "background_share", "boxes", "lighting", "background_complexity",
                    "integrity", "process", "annotation_quality", "gates", "gate_summary"):
            self.assertIn(key, metrics)
        self.assertTrue(metrics["background_complexity"]["measured"])
        self.assertEqual(metrics["gate_summary"]["blocking_failed"], 0)
        self.assertEqual({g["id"] for g in metrics["gates"]} >= {"integrity", "anonymization"},
                         True)
        html = (self.out / "quality_report.html").read_text()
        self.assertIn("Gates", html)
        self.assertIn("NOT DONE", html)
        self.assertIn("prefers-color-scheme", html)
        self.assertIsNone(re.search(r"https?://", html))
        self.assertIn("quality_report.html", out)

    def test_blocking_gate_exits_1_and_still_writes(self):
        (self.data.frames_dir / self.data.index_rows[0]["rel_path"]).unlink()
        code, _, err = self.run_cli()
        self.assertEqual(code, 1)
        self.assertIn("integrity", err)
        self.assertTrue((self.out / "metrics.json").is_file())
        self.assertTrue((self.out / "quality_report.html").is_file())

    def test_without_optional_inputs(self):
        self.data.extract_config.unlink()
        code, _, err = self.run_cli(redundancy=False)
        self.assertEqual(code, 0, err)
        metrics = json.loads((self.out / "metrics.json").read_text())
        self.assertFalse(metrics["process"]["redundancy"]["given"])
        self.assertIsNone(metrics["process"]["flags"]["calibrated"])

    def test_unreadable_inputs_exit_2(self):
        cases = {
            "missing labels": lambda: (self.data.labels_dir / "boxes.csv").unlink(),
            "bad meta": lambda: (self.data.labels_dir / "meta.json").write_text("{"),
            "missing index": lambda: self.data.index.unlink(),
            "missing column": lambda: self.data.manifest.write_text("video_id\nx\n"),
            "missing redundancy": lambda: self.data.redundancy.unlink(),
        }
        for name, breaker in cases.items():
            with self.subTest(name=name):
                self.setUp()
                breaker()
                self.assertEqual(self.run_cli()[0], 2)

    def test_invalid_config_and_frames_dir_exit_2(self):
        config = Path(self._tmp.name) / "gates.json"
        config.write_text(json.dumps({"gates": [{"id": "nope"}]}))
        self.assertEqual(self.run_cli("--config", str(config))[0], 2)
        self.assertEqual(self.run_cli("--frames-dir", str(Path(self._tmp.name) / "none"))[0], 2)

    def test_default_output_dir_uses_labels_version(self):
        reports = Path("/r")
        self.assertEqual(default_output_dir(reports, Path("/l/v1"), {"version": "v7"}),
                         reports / "v7")
        self.assertEqual(default_output_dir(reports, Path("/l/v1"), None), reports / "v1")


class HtmlReportTest(unittest.TestCase):
    def test_escapes_values_and_has_no_external_urls(self):
        metrics = {"inputs": {"labels_dir": "<script>"}, "gate_summary": {
            "total": 1, "passed": 0, "warnings": 0, "blocking_failed": 1},
            "gates": [{"id": "integrity", "description": "x <b>", "severity": "blocking",
                       "status": "fail", "detail": "1 error"}]}
        html = render_report(metrics)
        self.assertNotIn("<script>", html)
        self.assertIn("&lt;script&gt;", html)
        self.assertIn("BLOCKED", html)
        self.assertIsNone(re.search(r"https?://", html))


if __name__ == "__main__":
    unittest.main()
