"""Smoke test for the public API of the s00_register package.

It replaces the test of the removed ``s00_register.py`` compatibility shim:
the names that shim re-exported must still be reachable from the package.
The behavior tests live in the other ``tests/s00_register/`` modules, split by layer.
"""

from __future__ import annotations

import unittest

from ml.data_cleaning import s00_register
from ml.data_cleaning.s00_register import cli
from ml.data_cleaning.s00_register.adapters import ffprobe_probe
from ml.data_cleaning.s00_register.application import build_manifest
from ml.data_cleaning.s00_register.domain import criteria, video_record


class PackageApiTest(unittest.TestCase):
    def test_exports_stage_api(self):
        self.assertIs(s00_register.build_manifest, build_manifest.build_manifest)
        self.assertIs(s00_register.evaluate_row, criteria.evaluate_row)
        self.assertEqual(s00_register.COLUMNS, video_record.COLUMNS)
        for name in ("parse_name", "probe_video", "write_manifest", "DEFAULT_NAME_REGEX"):
            self.assertTrue(hasattr(s00_register, name), name)

    def test_cli_and_probe_helpers_reachable(self):
        for name in ("main", "parse_args", "print_summary"):
            self.assertTrue(callable(getattr(cli, name)), name)
        self.assertTrue(callable(ffprobe_probe.parse_fps))


if __name__ == "__main__":
    unittest.main()
