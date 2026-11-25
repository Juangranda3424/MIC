"""Run a range of stages in-process, stop at the first failure and write a run log.

Each stage is called through its ``main(argv)``; nothing about a stage's
behaviour changes. Human checkpoints (flag calibration after extract, the
over-pruning review after redundancy) are printed as reminders, never run.

The ONP review is the one checkpoint that stops the run: without the
pipeline's ``onp_review`` the run ends after ``s05r_review export`` (or before
``s05_import_labels`` when the range starts there) with status
``paused_for_review`` and exit code 0, and prints what the human must do. With
``onp_review`` the ONP proposal stages are skipped.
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
    ONP_STAGES,
    PACKAGE_DIR,
    REVIEW_CONSUMER,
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
    status: str = "ok"  # ok | failed | paused_for_review
    paused_before: str | None = None
    skipped: list[dict] = field(default_factory=list)


def skip_reason(config: PipelineConfig | None) -> str | None:
    """Why the ONP proposal stages are skipped (``onp_review`` given), None when they run."""
    if config is None or config.onp_review is None:
        return None
    return f"onp_review is given: {config.onp_review}"


def pause_index(config: PipelineConfig | None, selected: list[str]) -> int | None:
    """Number of selected stages that run before the ONP review pause; None when no pause.

    Without ``onp_review`` the run pauses after ``s05r_review`` when it is
    selected, else before ``s05_import_labels`` when that is selected.
    """
    if config is None or config.onp_review is not None:
        return None
    if "s05r_review" in selected:
        return selected.index("s05r_review") + 1
    if REVIEW_CONSUMER in selected:
        return selected.index(REVIEW_CONSUMER)
    return None


def plan_lines(selected: list[str], config: PipelineConfig | None = None) -> list[str]:
    """The whole flow: built stages (run / skip / outside the range / after the review pause)
    and not-built ones with reasons."""
    reasons = dict(NOT_BUILT)
    skip = skip_reason(config)
    pause = pause_index(config, selected)
    paused = set(selected[pause:]) if pause is not None else set()
    last_run = selected[pause - 1] if pause else None
    lines = ["plan:"]
    for stage in STAGES:
        if stage not in selected:
            lines.append(f"  -    {stage}  (outside --from/--to)")
        elif skip and stage in ONP_STAGES:
            lines.append(f"  skip {stage}  ({skip})")
        elif stage in paused:
            lines.append(f"  -    {stage}  (after the ONP review pause)")
        else:
            lines.append(f"  run  {stage}" + ("  (then pause for the ONP review: onp_review not set)"
                                             if stage == last_run else ""))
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


def pause_lines(config: PipelineConfig, paths: PipelinePaths) -> list[str]:
    """What the human does at the ONP review pause, with exact commands."""
    rerun = f"python -m ml.data_cleaning.run --pipeline {config.source or config.name}"
    cvat = paths.review_cvat_dir
    return [
        f"PAUSED (human review): ONP proposals must be reviewed in CVAT before {REVIEW_CONSUMER} "
        "(onp_review is not set). To continue:",
        f"  1. review the batches in {cvat} in CVAT (see HOW_TO_REVIEW.md there) and export "
        "each completed task as COCO 1.0",
        f"  2. python -m ml.data_cleaning.s05r_review import --batches {cvat} "
        f"--cvat-export <task.zip> [--cvat-export ...] --output-dir {paths.review_onp_root} "
        f"--version {config.labels_version}",
        f'  3. set "onp_review": "{paths.review_onp_dir}" in the pipeline JSON'
        + (f" ({config.source})" if config.source else ""),
        f"  4. {rerun} --from {REVIEW_CONSUMER}",
    ]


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
    for line in plan_lines(stages, config):
        print(line)
    skip = skip_reason(config)
    pause = pause_index(config, stages)
    to_run = stages if pause is None else stages[:pause]
    for position, stage in enumerate(to_run, start=1):
        print(f"\n== [{position}/{len(stages)}] {stage} ==")
        if skip and stage in ONP_STAGES:
            result.skipped.append({"stage": stage, "reason": skip})
            print(f"-- {stage}: skipped ({skip})", flush=True)
            continue
        argv = build_argv(stage, config, paths, overwrite=overwrite)
        command = command_line(stage, argv)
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
                result.exit_code, result.failed_stage, result.status = code, stage, "failed"
                print(f"\nSTOPPED: {stage} failed with exit code {code}"
                      + (f" ({error})" if error else ""))
                break
        lines = checkpoint_lines(stage, config, paths, argv)
        if lines:
            result.checkpoints.append({"after": stage, "lines": lines})
            print("\n".join(lines))
    if pause is not None and result.exit_code == 0:
        lines = pause_lines(config, paths)
        result.status, result.paused_before = "paused_for_review", REVIEW_CONSUMER
        result.checkpoints.append({"after": to_run[-1] if to_run else None, "lines": lines})
        print("\n" + "\n".join(lines))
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
        "onp_review": str(config.onp_review) if config.onp_review else None,
        "status": result.status,
        "exit_code": result.exit_code,
        "failed_stage": result.failed_stage,
        "paused_before": result.paused_before,
        "stages": result.records,
        "skipped": result.skipped,
        "checkpoints": result.checkpoints,
        "not_built": [{"stage": name, "reason": reason} for name, reason in NOT_BUILT],
    })
    if result.status == "ok":
        print(f"\nOK: {len(result.records)} stage(s) ran")
    elif result.status == "paused_for_review":
        print(f"\nPAUSED: run stopped for the ONP review before {REVIEW_CONSUMER} "
              f"({len(result.records)} stage(s) ran)")
    print(f"run log written to {result.log_path}")
    return result
