"""Run a range of stages in-process, stop at the first failure and write a run log.

Each stage is called through its ``main(argv)``; nothing about a stage's
behaviour changes. Human checkpoints (flag calibration after extract, the
over-pruning review after redundancy) are printed as reminders, never run.
"""

from __future__ import annotations

import importlib
import json
import os
import tempfile
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping

from .pipeline import (
    NOT_BUILT,
    NOT_BUILT_AFTER,
    PACKAGE_DIR,
    STAGES,
    PipelineConfig,
    PipelinePaths,
    build_argv,
    command_line,
    option_value,
    paths_for,
)

StageRunner = Callable[[list[str]], int]

DEFAULT_EXTRACT_CONFIG = PACKAGE_DIR / "s01_extract/config/extract_config.json"
DEFAULT_REDUNDANCY_CONFIG = PACKAGE_DIR / "s02_redundancy/config/redundancy_config.json"


def default_runner(stage: str) -> StageRunner:
    """Import ``ml.data_cleaning.<stage>.cli`` lazily and return its ``main``."""
    return importlib.import_module(f"ml.data_cleaning.{stage}.cli").main


@dataclass
class RunResult:
    exit_code: int
    failed_stage: str | None = None
    log_path: Path | None = None
    records: list[dict] = field(default_factory=list)
    checkpoints: list[dict] = field(default_factory=list)


def plan_lines(selected: list[str]) -> list[str]:
    """The whole flow: built stages (run / outside the range) and not-built ones with reasons."""
    reasons = dict(NOT_BUILT)
    lines = ["plan:"]
    for stage in STAGES:
        mark = "run " if stage in selected else "-   "
        lines.append(f"  {mark} {stage}" + ("" if stage in selected else "  (outside --from/--to)"))
        for skipped, after in NOT_BUILT_AFTER.items():
            if after == stage:
                lines.append(f"  skip {skipped}  (not built — skipped: {reasons[skipped]})")
    return lines


def _read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def checkpoint_lines(stage: str, config: PipelineConfig, paths: PipelinePaths,
                     argv: list[str]) -> list[str]:
    """Reminder lines for a human checkpoint after ``stage``; empty when none is due."""
    py = "python -m ml.data_cleaning"
    rerun = f"python -m ml.data_cleaning.run --pipeline {config.source or config.name}"
    if stage == "s01_extract":
        cfg_path = Path(option_value(argv, "--config") or DEFAULT_EXTRACT_CONFIG)
        flags = (_read_json(cfg_path) or {}).get("flags")
        if not isinstance(flags, dict) or any(v is not None for v in flags.values()):
            return []
        calib = paths.index.parent / "calibration"
        sample = calib / "calibration_sample.csv"
        return [
            f"CHECKPOINT (human): extract flag thresholds are null in {cfg_path}; "
            "frames carry no blurry/dark/saturated flags. To calibrate (train/val only):",
            f"  {py}.s01_extract.calibrate sample --index {paths.index} --out-dir {calib}",
            f"  {py}.s01_extract.calibrate review --sample {sample} --frames-dir {paths.frames_dir}",
            f"  {py}.s01_extract.calibrate fit --sample {sample} --config {cfg_path} [--write]",
            f"  then: {rerun} --from s01_extract --overwrite",
        ]
    if stage == "s02_redundancy":
        cfg_path = Path(option_value(argv, "--config") or DEFAULT_REDUNDANCY_CONFIG)
        if (_read_json(cfg_path) or {}).get("apply") is not False:
            return []
        review = paths.redundancy.parent / "redundancy_review.csv"
        return [
            f"CHECKPOINT (human): redundancy is report-only (apply: false in {cfg_path}); "
            "every frame stays selected. To review over-pruning:",
            f"  {py}.s02_redundancy.review sample --index {paths.redundancy} --output {review}",
            f"  {py}.s02_redundancy.review serve --review {review} "
            f"--frames-index {paths.index} --frames-dir {paths.frames_dir}",
            f"  {py}.s02_redundancy.review report --review {review}",
            f"  then, if acceptable: set apply to true and {rerun} --from s02_redundancy --overwrite",
        ]
    return []


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _call(runner: StageRunner, argv: list[str]) -> tuple[int, str | None]:
    """Run one stage; SystemExit and exceptions become exit codes."""
    try:
        code = runner(list(argv))
    except SystemExit as exc:  # argparse errors and stage sys.exit calls
        code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
        return code, None
    except Exception as exc:  # noqa: BLE001 - one failing stage must not hide the run log
        traceback.print_exc()
        return 1, f"{type(exc).__name__}: {exc}"
    return (0 if code is None else int(code)), None


def run_pipeline(config: PipelineConfig, stages: list[str], *, overwrite: bool = False,
                 dry_run: bool = False, runners: Mapping[str, StageRunner] | None = None,
                 clock: Callable[[], float] = time.monotonic,
                 now: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> RunResult:
    """Run ``stages`` in order (or print them with ``dry_run``); see the module docstring."""
    paths = paths_for(config)
    started_at = now()
    result = RunResult(exit_code=0)
    print(f"pipeline: {config.name} ({config.source or 'in-memory config'})")
    print(f"profile: {config.profile}  raw input: {config.raw_input}  data root: {config.data_root}")
    for line in plan_lines(stages):
        print(line)
    for position, stage in enumerate(stages, start=1):
        argv = build_argv(stage, config, paths, overwrite=overwrite)
        command = command_line(stage, argv)
        print(f"\n== [{position}/{len(stages)}] {stage} ==")
        print(command, flush=True)
        if not dry_run:
            runner = (runners or {}).get(stage) or default_runner(stage)
            t0 = clock()
            code, error = _call(runner, argv)
            record = {"stage": stage, "argv": argv, "command": command, "exit_code": code,
                      "duration_s": round(clock() - t0, 1)}
            if error:
                record["error"] = error
            result.records.append(record)
            print(f"-- {stage}: exit {code} in {record['duration_s']} s", flush=True)
            if code != 0:
                result.exit_code, result.failed_stage = code, stage
                print(f"\nSTOPPED: {stage} failed with exit code {code}"
                      + (f" ({error})" if error else ""))
                break
        lines = checkpoint_lines(stage, config, paths, argv)
        if lines:
            result.checkpoints.append({"after": stage, "lines": lines})
            print("\n".join(lines))
    if dry_run:
        print("\ndry run: nothing was executed")
        return result
    result.log_path = paths.runs_dir / f"{started_at:%Y%m%dT%H%M%SZ}_{config.name}.json"
    _write_json(result.log_path, {
        "pipeline": config.name,
        "pipeline_file": str(config.source) if config.source else None,
        "started_at": started_at.isoformat(),
        "finished_at": now().isoformat(),
        "stages_selected": stages,
        "overwrite": overwrite,
        "status": "ok" if result.exit_code == 0 else "failed",
        "exit_code": result.exit_code,
        "failed_stage": result.failed_stage,
        "stages": result.records,
        "checkpoints": result.checkpoints,
        "not_built": [{"stage": name, "reason": reason} for name, reason in NOT_BUILT],
    })
    if result.exit_code == 0:
        print(f"\nOK: {len(result.records)} stage(s) ran")
    print(f"run log written to {result.log_path}")
    return result
