"""Tests for the orchestrator CLI: argument errors and the shipped uclm dry run."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from ml.data_cleaning.run.cli import main
from ml.data_cleaning.run.pipeline import PIPELINES_DIR, PROJECT_ROOT, STAGES


def call(argv: list[str], runners=None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv, runners=runners)
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def test_uclm_dry_run_prints_commands_until_the_review_pause(self):
        called = []
        runners = {stage: (lambda argv, s=stage: called.append(s) or 0) for stage in STAGES}
        code, out, _ = call(["--pipeline", "uclm", "--dry-run"], runners=runners)
        self.assertEqual(code, 0)
        self.assertEqual(called, [])
        pause = STAGES.index("s05_import_labels")
        for stage in STAGES[:pause]:
            self.assertIn(f"python -m ml.data_cleaning.{stage} ", out)
        for stage in STAGES[pause:]:
            self.assertNotIn(f"python -m ml.data_cleaning.{stage} ", out)
        self.assertIn("PAUSED (human review)", out)
        self.assertIn(f"--pipeline {PIPELINES_DIR / 'uclm.json'} --from s05_import_labels", out)

    def test_dry_run_with_onp_review_prints_every_other_stage_command(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = json.loads((PIPELINES_DIR / "uclm.json").read_text(encoding="utf-8"))
            data["onp_review"] = "ml/datasets/review/onp/v1"
            path = Path(tmp) / "uclm_reviewed.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            code, out, err = call(["--pipeline", str(path), "--dry-run"])
        self.assertEqual((code, err), (0, ""))
        for stage in STAGES:
            shown = stage not in ("s05a_preannotate", "s05r_review")
            self.assertEqual(f"python -m ml.data_cleaning.{stage} " in out, shown, stage)
        self.assertIn(f"--reviewed-onp {PROJECT_ROOT / 'ml/datasets/review/onp/v1'}", out)
        self.assertNotIn("PAUSED", out)

    def test_invalid_onp_review_exits_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = json.loads((PIPELINES_DIR / "uclm.json").read_text(encoding="utf-8"))
            data["onp_review"] = 7
            path = Path(tmp) / "bad.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            code, out, err = call(["--pipeline", str(path), "--dry-run"])
        self.assertEqual((code, out), (2, ""))
        self.assertIn("ERROR: 'onp_review' must be a non-empty string", err)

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

    def test_raw_input_option_overrides_the_pipeline_value(self):
        code, out, err = call(["--pipeline", "uclm", "--dry-run", "--raw-input", "/videos/uclm"])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("python -m ml.data_cleaning.s00_register --input /videos/uclm ", out)
        self.assertIn("python -m ml.data_cleaning.s01_extract --input /videos/uclm ", out)

    def test_raw_input_option_replaces_a_placeholder(self):
        code, out, err = call(["--pipeline", "own_recordings", "--dry-run",
                               "--raw-input", "/videos/own"])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("python -m ml.data_cleaning.s00_register --input /videos/own ", out)

    def test_own_recordings_dry_run_shows_the_whole_chain(self):
        code, out, err = call(["--pipeline", "own_recordings", "--dry-run",
                               "--raw-input", "/videos/own"])
        self.assertEqual((code, err), (0, ""))
        self.assertIn("split_groups_own_recordings.json", out)
        for stage in ("s05a_preannotate", "s05r_review"):
            with self.subTest(stage=stage):
                self.assertIn(stage, out)

    def test_without_raw_input_the_pipeline_value_is_used(self):
        code, out, _ = call(["--pipeline", "uclm", "--dry-run", "--to", "s00_register"])
        self.assertEqual(code, 0)
        self.assertIn("ml/datasets/raw/Gun_Action_Recognition_Dataset", out)

    def test_invalid_pipeline_exits_2(self):
        code, _, err = call(["--pipeline", "own_recordings", "--dry-run"])
        self.assertEqual(code, 2)
        self.assertIn("placeholder", err)
        code, _, err = call(["--pipeline", "no_such_pipeline", "--dry-run"])
        self.assertEqual(code, 2)
        self.assertIn("unknown pipeline", err)


if __name__ == "__main__":
    unittest.main()
