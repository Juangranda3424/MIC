"""Tests for the orchestrator: execution order, stop on failure, dry run, checkpoints, run log."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from ml.data_cleaning.run.orchestrator import run_pipeline
from ml.data_cleaning.run.pipeline import STAGES, PipelineConfig, derive_paths


class FakeStages:
    """Stage runners that record their argv and return a scripted exit code."""

    def __init__(self, codes: dict[str, int] | None = None, raises: str | None = None):
        self.codes = codes or {}
        self.raises = raises
        self.calls: list[tuple[str, list[str]]] = []

    def runners(self) -> dict:
        return {stage: self._runner(stage) for stage in STAGES}

    def _runner(self, stage: str):
        def run(argv: list[str]) -> int:
            self.calls.append((stage, list(argv)))
            if stage == self.raises:
                raise RuntimeError("boom")
            code = self.codes.get(stage, 0)
            if code == "exit":
                raise SystemExit(2)
            return code
        return run


class Clock:
    """Monotonic clock advancing one second per call."""

    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        self.t += 1.0
        return self.t


NOW = datetime(2026, 10, 20, 12, 30, 5, tzinfo=timezone.utc)


class OrchestratorTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.extract_cfg = self.root / "extract.json"
        self.redundancy_cfg = self.root / "redundancy.json"
        self.write_configs(flags_null=False, apply=True)

    def write_configs(self, flags_null: bool, apply: bool):
        flags = {"min_sharpness": None if flags_null else 50.0, "min_luma": None,
                 "max_saturated_pct": None}
        self.extract_cfg.write_text(json.dumps({"fps": 2.0, "flags": flags}), encoding="utf-8")
        self.redundancy_cfg.write_text(json.dumps({"apply": apply}), encoding="utf-8")

    def config(self, **extra) -> PipelineConfig:
        extra_args = {"s01_extract": ["--config", str(self.extract_cfg)],
                      "s02_redundancy": ["--config", str(self.redundancy_cfg)]}
        extra_args.update(extra)
        return PipelineConfig.from_dict({
            "name": "demo", "profile": "uclm", "raw_input": "/videos",
            "data_root": str(self.root / "data"), "labels_version": "v1",
            "dataset_name": "demo_v1", "card_config": "uclm", "extra_args": extra_args})

    def execute(self, stages=None, fakes=None, **kwargs):
        fakes = fakes or FakeStages()
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            result = run_pipeline(self.config(), list(stages or STAGES),
                                  runners=fakes.runners(), clock=Clock(),
                                  now=lambda: NOW, **kwargs)
        return result, fakes, out.getvalue()

    def test_runs_every_selected_stage_in_order_with_headers(self):
        result, fakes, out = self.execute()
        self.assertEqual(result.exit_code, 0)
        self.assertEqual([stage for stage, _ in fakes.calls], list(STAGES))
        self.assertIn("[1/8] s00_register", out)
        self.assertIn("[8/8] s10_export", out)
        self.assertIn("not built", out)
        self.assertIn("s03_anonymize", out)

    def test_stops_at_first_failure_and_reports_stage_and_code(self):
        result, fakes, out = self.execute(fakes=FakeStages({"s02_redundancy": 1}))
        self.assertEqual(result.exit_code, 1)
        self.assertEqual(result.failed_stage, "s02_redundancy")
        self.assertEqual([s for s, _ in fakes.calls][-1], "s02_redundancy")
        self.assertEqual(len(fakes.calls), 4)
        self.assertIn("s02_redundancy failed with exit code 1", out)

    def test_system_exit_and_exceptions_count_as_failures(self):
        result, fakes, _ = self.execute(fakes=FakeStages({"s00_split": "exit"}))
        self.assertEqual((result.exit_code, result.failed_stage), (2, "s00_split"))
        result, fakes, out = self.execute(fakes=FakeStages(raises="s00_register"))
        self.assertEqual((result.exit_code, result.failed_stage), (1, "s00_register"))
        self.assertIn("boom", out)
        self.assertEqual(len(fakes.calls), 1)

    def test_overwrite_is_forwarded_only_to_supporting_stages(self):
        _, fakes, _ = self.execute(overwrite=True)
        with_flag = {stage for stage, argv in fakes.calls if "--overwrite" in argv}
        self.assertEqual(with_flag, {"s01_extract", "s05_import_labels", "s08_materialize"})

    def test_dry_run_prints_commands_and_calls_nothing(self):
        result, fakes, out = self.execute(dry_run=True)
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(fakes.calls, [])
        self.assertIsNone(result.log_path)
        for stage in STAGES:
            self.assertIn(f"python -m ml.data_cleaning.{stage} ", out)
        self.assertFalse((self.root / "data/runs").exists())

    def test_range_runs_only_selected_stages(self):
        _, fakes, out = self.execute(stages=["s07_quality", "s08_materialize"])
        self.assertEqual([s for s, _ in fakes.calls], ["s07_quality", "s08_materialize"])
        self.assertIn("[1/2] s07_quality", out)

    def test_run_log_records_stages_argv_codes_and_durations(self):
        result, fakes, _ = self.execute(fakes=FakeStages({"s05_import_labels": 2}))
        expected = self.root / "data/runs/20261020T123005Z_demo.json"
        self.assertEqual(result.log_path, expected)
        log = json.loads(expected.read_text(encoding="utf-8"))
        self.assertEqual(log["pipeline"], "demo")
        self.assertEqual(log["status"], "failed")
        self.assertEqual(log["failed_stage"], "s05_import_labels")
        self.assertEqual(log["exit_code"], 2)
        self.assertEqual([s["stage"] for s in log["stages"]], [s for s, _ in fakes.calls])
        first = log["stages"][0]
        self.assertEqual(first["argv"], fakes.calls[0][1])
        self.assertEqual(first["exit_code"], 0)
        self.assertEqual(first["duration_s"], 1.0)
        self.assertTrue(first["command"].startswith("python -m ml.data_cleaning.s00_register"))
        self.assertEqual(log["stages"][-1]["exit_code"], 2)

    def test_successful_run_log_status_ok(self):
        result, _, out = self.execute()
        log = json.loads(result.log_path.read_text(encoding="utf-8"))
        self.assertEqual((log["status"], log["exit_code"], log["failed_stage"]), ("ok", 0, None))
        self.assertIn(str(result.log_path), out)

    def test_checkpoints_remind_without_failing(self):
        self.write_configs(flags_null=True, apply=False)
        result, fakes, out = self.execute()
        self.assertEqual(result.exit_code, 0)
        self.assertEqual(len(fakes.calls), len(STAGES))
        paths = derive_paths(self.root / "data", "v1", "demo_v1")
        self.assertIn("CHECKPOINT", out)
        self.assertIn(f"python -m ml.data_cleaning.s01_extract.calibrate sample --index {paths.index}",
                      out)
        self.assertIn("python -m ml.data_cleaning.s02_redundancy.review sample", out)
        self.assertIn(f"--index {paths.redundancy}", out)
        log = json.loads(result.log_path.read_text(encoding="utf-8"))
        self.assertEqual(len(log["checkpoints"]), 2)

    def test_no_checkpoint_when_calibrated_and_applied(self):
        _, _, out = self.execute()
        self.assertNotIn("CHECKPOINT", out)

    def test_checkpoints_appear_in_dry_run(self):
        self.write_configs(flags_null=True, apply=False)
        _, _, out = self.execute(dry_run=True)
        self.assertEqual(out.count("CHECKPOINT"), 2)


if __name__ == "__main__":
    unittest.main()
