"""Smoke test for the s00_register compatibility shim.

The behavior tests live in ``tests/register/``, split by layer.
"""

from __future__ import annotations

import unittest

from ml.data_cleaning import register, s00_register
from ml.data_cleaning.register import cli


class ShimTest(unittest.TestCase):
    def test_reexports_package_api(self):
        self.assertIs(s00_register.main, cli.main)
        self.assertIs(s00_register.build_manifest, register.build_manifest)
        self.assertIs(s00_register.evaluate_row, register.evaluate_row)
        self.assertEqual(s00_register.COLUMNS, register.COLUMNS)
        for name in ("parse_name", "parse_fps", "probe_video", "write_manifest",
                     "print_summary", "DEFAULT_NAME_REGEX"):
            self.assertTrue(hasattr(s00_register, name), name)


if __name__ == "__main__":
    unittest.main()
