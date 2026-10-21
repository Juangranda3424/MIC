"""Tests for the orchestrator CLI: argument errors and the shipped uclm dry run."""

from __future__ import annotations

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from ml.data_cleaning.run.cli import main
from ml.data_cleaning.run.pipeline import STAGES


def call(argv: list[str], runners=None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, runners=runners)
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def test_uclm_dry_run_prints_every_stage_command(self):
        called = []
        runners = {stage: (lambda argv, s=stage: called.append(s) or 0) for stage in STAGES}
        code, out, _ = call(["--pipeline", "uclm", "--dry-run"], runners=runners)
        self.assertEqual(code, 0)
        self.assertEqual(called, [])
        for stage in STAGES:
            self.assertIn(f"python -m ml.data_cleaning.{stage} ", out)

    def test_dry_run_with_range(self):
        code, out, _ = call(["--pipeline", "uclm", "--dry-run", "--from", "s07_quality",
                             "--to", "s08_materialize"])
        self.assertEqual(code, 0)
        self.assertIn("python -m ml.data_cleaning.s07_quality ", out)
        self.assertNotIn("python -m ml.data_cleaning.s10_export ", out)
        self.assertNotIn("python -m ml.data_cleaning.s00_register ", out)

    def test_invalid_stage_name_exits_2(self):
        code, _, err = call(["--pipeline", "uclm", "--from", "s99_nope", "--dry-run"])
        self.assertEqual(code, 2)
        self.assertIn("unknown stage", err)

    def test_invalid_pipeline_exits_2(self):
        code, _, err = call(["--pipeline", "own_recordings", "--dry-run"])
        self.assertEqual(code, 2)
        self.assertIn("placeholder", err)
        code, _, err = call(["--pipeline", "no_such_pipeline", "--dry-run"])
        self.assertEqual(code, 2)
        self.assertIn("unknown pipeline", err)


if __name__ == "__main__":
    unittest.main()
