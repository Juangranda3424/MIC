"""Tests for the orchestrator: execution order, stop on failure, dry run, checkpoints, run log."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

from ml.data_cleaning.common.profile import load_profile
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
ONP_STAGES = ("s05a_preannotate", "s05r_review")
REVIEWED = "/review/onp/v1"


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

    def config(self, onp_review: str | None = REVIEWED, **extra) -> PipelineConfig:
        """Demo pipeline; ``onp_review`` defaults to a reviewed version (None omits the key)."""
        extra_args = {"s01_extract": ["--config", str(self.extract_cfg)],
                      "s02_redundancy": ["--config", str(self.redundancy_cfg)]}
        extra_args.update(extra)
        data = {"name": "demo", "profile": "uclm", "raw_input": "/videos",
                "data_root": str(self.root / "data"), "labels_version": "v1",
                "dataset_name": "demo_v1", "card_config": "uclm", "extra_args": extra_args}
        if onp_review is not None:
            data["onp_review"] = onp_review
        return PipelineConfig.from_dict(data)

    def execute(self, stages=None, fakes=None, onp_review: str | None = REVIEWED, **kwargs):
        fakes = fakes or FakeStages()
        out = io.StringIO()
        with redirect_stdout(out), redirect_stderr(io.StringIO()):
            result = run_pipeline(self.config(onp_review), list(stages or STAGES),
                                  runners=fakes.runners(), clock=Clock(),
                                  now=lambda: NOW, **kwargs)
        return result, fakes, out.getvalue()

    def test_runs_every_selected_stage_in_order_with_headers(self):
        result, fakes, out = self.execute()
        self.assertEqual(result.exit_code, 0)
        self.assertEqual([stage for stage, _ in fakes.calls],
                         [stage for stage in STAGES if stage not in ONP_STAGES])
        self.assertIn("[1/10] s00_register", out)
        self.assertIn("[10/10] s10_export", out)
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
            shown = stage not in ONP_STAGES
            self.assertEqual(f"python -m ml.data_cleaning.{stage} " in out, shown, stage)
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
        self.assertEqual(len(fakes.calls), len(STAGES) - len(ONP_STAGES))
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

    # --- ONP pre-annotation and review (L20) ---

    def test_dry_run_shows_the_native_inputs_of_s05a(self):
        data = load_profile("mock_attack").to_dict()
        plain = self.root / "plain.json"
        plain.write_text(json.dumps(data), encoding="utf-8")
        data["onp_native_labels"] = {"smartphone": "celular"}
        native = self.root / "native.json"
        native.write_text(json.dumps(data), encoding="utf-8")
        shown = {}
        for name, profile in (("plain", plain), ("native", native)):
            config = PipelineConfig.from_dict({
                "name": "demo", "profile": str(profile), "raw_input": "/videos",
                "data_root": str(self.root / "data"), "labels_version": "v1",
                "dataset_name": "demo_v1", "card_config": "uclm"})
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                run_pipeline(config, ["s05a_preannotate"], runners=FakeStages().runners(),
                             clock=Clock(), now=lambda: NOW, dry_run=True)
            shown[name] = next(line for line in out.getvalue().splitlines()
                               if "ml.data_cleaning.s05a_preannotate " in line)
        paths = derive_paths(self.root / "data", "v1", "demo_v1")
        self.assertNotIn("--profile", shown["plain"])
        self.assertTrue(shown["native"].startswith(shown["plain"].rstrip()))
        self.assertTrue(shown["native"].endswith(
            f"--profile {native} --input /videos --manifest {paths.manifest}"))

    def test_onp_review_skips_preannotate_and_review_and_feeds_import_labels(self):
        result, fakes, out = self.execute()
        called = dict(fakes.calls)
        self.assertFalse(set(ONP_STAGES) & set(called))
        argv = called["s05_import_labels"]
        self.assertEqual(argv[argv.index("--reviewed-onp") + 1], REVIEWED)
        self.assertIn("[5/10] s05a_preannotate", out)
        self.assertIn(f"-- s05a_preannotate: skipped (onp_review is given: {REVIEWED})", out)
        self.assertIn(f"-- s05r_review: skipped (onp_review is given: {REVIEWED})", out)
        self.assertIn(f"  skip s05a_preannotate  (onp_review is given: {REVIEWED})", out)
        self.assertNotIn("python -m ml.data_cleaning.s05a_preannotate", out)
        self.assertIn("OK: 8 stage(s) ran", out)
        log = json.loads(result.log_path.read_text(encoding="utf-8"))
        self.assertEqual(log["status"], "ok")
        self.assertEqual(log["onp_review"], REVIEWED)
        self.assertEqual(log["skipped"], [
            {"stage": stage, "reason": f"onp_review is given: {REVIEWED}"}
            for stage in ONP_STAGES])
        self.assertNotIn("s05a_preannotate", [s["stage"] for s in log["stages"]])

    def pause_expectations(self, out: str, log: dict, ran: list[str], called: list[str]):
        paths = derive_paths(self.root / "data", "v1", "demo_v1")
        cvat, onp = paths.review_cvat_dir, paths.review_onp_dir
        self.assertEqual(called, ran)
        self.assertIn("PAUSED (human review)", out)
        self.assertIn(f"review the batches in {cvat} in CVAT", out)
        self.assertIn(f"python -m ml.data_cleaning.s05r_review import --batches {cvat} "
                      f"--cvat-export <task.zip> [--cvat-export ...] --output-dir "
                      f"{paths.review_onp_root} --version v1", out)
        self.assertIn(f'set "onp_review": "{onp}" in the pipeline JSON', out)
        self.assertIn("python -m ml.data_cleaning.run --pipeline demo --from s05_import_labels",
                      out)
        self.assertNotIn("OK:", out)
        self.assertEqual((log["status"], log["exit_code"], log["failed_stage"]),
                         ("paused_for_review", 0, None))
        self.assertEqual(log["paused_before"], "s05_import_labels")
        self.assertIsNone(log["onp_review"])
        self.assertEqual([s["stage"] for s in log["stages"]], ran)
        pause = log["checkpoints"][-1]
        self.assertTrue(pause["lines"][0].startswith("PAUSED (human review)"))

    def test_without_onp_review_the_run_pauses_after_review_export(self):
        result, fakes, out = self.execute(onp_review=None)
        self.assertEqual((result.exit_code, result.failed_stage, result.status),
                         (0, None, "paused_for_review"))
        ran = list(STAGES[:STAGES.index("s05r_review") + 1])
        log = json.loads(result.log_path.read_text(encoding="utf-8"))
        self.pause_expectations(out, log, ran, [s for s, _ in fakes.calls])
        self.assertEqual(log["checkpoints"][-1]["after"], "s05r_review")
        self.assertEqual(log["skipped"], [])
        self.assertNotIn("python -m ml.data_cleaning.s05_import_labels", out)
        self.assertIn("PAUSED: run stopped for the ONP review before s05_import_labels", out)
        self.assertIn(str(result.log_path), out)

    def test_without_onp_review_onp_stages_receive_derived_argv(self):
        _, fakes, _ = self.execute(onp_review=None, overwrite=True)
        called = dict(fakes.calls)
        data = self.root / "data"
        self.assertEqual(called["s05a_preannotate"], [
            "--index", f"{data}/interim/frames_index.csv",
            "--frames-dir", f"{data}/interim/frames",
            "--output-dir", f"{data}/preannotations", "--version", "v1", "--overwrite"])
        self.assertEqual(called["s05r_review"], [
            "export", "--proposals", f"{data}/preannotations/v1",
            "--frames-dir", f"{data}/interim/frames",
            "--output-dir", f"{data}/review/cvat", "--version", "v1", "--overwrite"])

    def test_failed_review_export_is_a_failure_not_a_pause(self):
        result, fakes, out = self.execute(onp_review=None, fakes=FakeStages({"s05r_review": 2}))
        self.assertEqual((result.exit_code, result.failed_stage, result.status),
                         (2, "s05r_review", "failed"))
        self.assertNotIn("PAUSED", out)
        log = json.loads(result.log_path.read_text(encoding="utf-8"))
        self.assertEqual(log["status"], "failed")
        self.assertIsNone(log["paused_before"])

    def test_from_import_labels_without_onp_review_pauses_before_it(self):
        stages = list(STAGES[STAGES.index("s05_import_labels"):])
        result, fakes, out = self.execute(stages=stages, onp_review=None)
        self.assertEqual((result.exit_code, result.status), (0, "paused_for_review"))
        log = json.loads(result.log_path.read_text(encoding="utf-8"))
        self.pause_expectations(out, log, [], [s for s, _ in fakes.calls])
        self.assertIsNone(log["checkpoints"][-1]["after"])
        self.assertNotIn("python -m ml.data_cleaning.s07_quality", out)

    def test_range_after_import_labels_does_not_pause(self):
        result, fakes, out = self.execute(stages=["s07_quality", "s08_materialize"],
                                          onp_review=None)
        self.assertEqual((result.exit_code, result.status), (0, "ok"))
        self.assertEqual([s for s, _ in fakes.calls], ["s07_quality", "s08_materialize"])
        self.assertNotIn("PAUSED", out)

    def test_dry_run_shows_the_pause_and_runs_nothing(self):
        result, fakes, out = self.execute(onp_review=None, dry_run=True)
        self.assertEqual((result.exit_code, result.status), (0, "paused_for_review"))
        self.assertEqual(fakes.calls, [])
        self.assertIn("python -m ml.data_cleaning.s05a_preannotate ", out)
        self.assertIn("python -m ml.data_cleaning.s05r_review export ", out)
        self.assertIn("PAUSED (human review)", out)
        self.assertIn("  run  s05r_review  (then pause for the ONP review: onp_review not set)",
                      out)
        self.assertIn("  -    s05_import_labels  (after the ONP review pause)", out)
        self.assertNotIn("python -m ml.data_cleaning.s05_import_labels", out)
        self.assertIn("dry run: nothing was executed", out)
        self.assertFalse((self.root / "data/runs").exists())

    def test_dry_run_shows_the_skip_with_onp_review(self):
        _, fakes, out = self.execute(dry_run=True)
        self.assertEqual(fakes.calls, [])
        self.assertIn(f"-- s05r_review: skipped (onp_review is given: {REVIEWED})", out)
        self.assertIn(f"python -m ml.data_cleaning.s05_import_labels ", out)
        self.assertIn(f"--reviewed-onp {REVIEWED}", out)
        self.assertNotIn("PAUSED", out)


if __name__ == "__main__":
    unittest.main()
