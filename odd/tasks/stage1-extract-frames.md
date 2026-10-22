# Feature: stage1-extract-frames

## Objective
Stage 1 of the curation flow (FLUJO_CURACION_DATOS_YOLO.md): extract frames at a fixed fps from every video that has a split, compute technical metrics per frame, and flag instead of delete. Only unusable frames (black, frozen, corrupt) are discarded.

## Problem / why
Blurry or dark frames must stay in the dataset with a flag: the requirements ask for robustness to blur and low light, and the test set must include those conditions. Deleting them would bias train and test toward clean images.

## Decisions
- Dependencies: numpy + Pillow in `.venv`, added to `ml/requirements.txt` (user-confirmed 2026-10-20). ffmpeg (on PATH) decodes and extracts.
- Uniform sampling at a configurable fps (default 2, same as the old `extract_frames.py`). Denser sampling inside `event_windows` is deferred: UCLM has no event windows yet.
- Index stored as CSV (`frames_index.csv`), not parquet: pyarrow/pandas are not installed.
- Flag thresholds (blurry, dark, saturated) stay `null` until the manual calibration of 100 frames; discard thresholds (black, frozen) get conservative defaults.
- Branch stacked on `feat/stage0-split-freeze` (PR #11 not merged yet).

## Scope
- New stage package `ml/data_cleaning/extract/` mirroring `split/` (domain / application / adapters / cli).
- Config `ml/data_cleaning/extract/config/extract_config.json`.
- Tests under `ml/data_cleaning/tests/extract/`.
- `ml/requirements.txt`, `ml/data_cleaning/README.md`.
- `docs/PROC/` is written by the user; agents do not edit it (user decision 2026-10-20).

## Out of scope
Event-window densification, redundancy pruning (stage 2), anonymization (stage 3). Partner training code (`ml/scripts/train.py`) is not touched.

## Tasks
- [x] T1 Domain: per-frame metrics (Laplacian variance, mean luminance, % saturated pixels, mean abs diff vs previous frame), flag/discard rules, config model with validation. Add numpy + Pillow.
  Route: delegated writer (trigger: 2+ non-trivial files).
- [x] T2 Adapters + application + CLI: read manifest + split assignment, extract with ffmpeg to `ml/datasets/interim/frames/<video_id>/`, write `frames_index.csv`, summary; run on the full dataset.
  Route: delegated writer (trigger: 2+ non-trivial files).
- [x] T3 Calibration sample (100 random frames, fixed seed, CSV with empty `judgment` column) + README docs. PROC-01 Paso 3 is out of scope: the user writes it.
  Route: delegated writer (trigger: 2+ non-trivial files).
- [x] T3b Calibration: train+val only sample and local web review page (user request 2026-10-20). Route: delegated writer (trigger: 2+ non-trivial files).

## Acceptance criteria
- Every video with a split produces frames and index rows; a video that fails to decode is reported, not silently skipped.
- Blurry/dark/saturated frames are kept with flags; only black, frozen or corrupt frames get `status=discarded` with a reason.
- Index rows carry `video_id`, `split`, source frame number and timestamp, so each frame traces back to its video.
- All tests pass: `.venv/bin/python -m unittest discover -s ml/data_cleaning/tests -t .`

## Delivery
Strategy: ask-on-risk. Forecast ~800 authored lines (code + tests + docs). Chain strategy: stacked-to-main (user-confirmed 2026-10-20), one PR per task:

| PR | Branch | Holds | Base |
|----|--------|-------|------|
| 1 | `feat/stage1-01-frame-metrics` | T1 + this document | `feat/stage0-split-freeze` (retarget to `main` after #11) |
| 2 | `feat/stage1-02-extract-cli` | T2 | PR 1 branch |
| 3 | `feat/stage1-03-calibration-docs` | T3 | PR 2 branch |

## Progress / evidence
- T1: tests written first. RED: `Ran 86 tests`, `FAILED (errors=3)` (the 3 new extract test modules fail to import: package missing). GREEN: `Ran 124 tests`, `OK` (83 existing + 41 new extract tests). Deps installed in `.venv`: numpy 2.5.4, Pillow 12.3.0 (kept inside the `Pillow>=10,<13` pin); `numpy>=2,<3` added to `ml/requirements.txt`. Commit `4347635`.
- T2: tests written first. RED: `Ran 101 tests`, `FAILED (errors=6)` (new modules missing; helpers import `ports`, so the T1 test modules failed to import too). GREEN: `Ran 157 tests`, `OK` (124 existing + 33 new: sampling, application, CLI, adapters incl. a real ffmpeg integration test on a synthetic `testsrc` video). Added domain helper `domain/sampling.py` (`sampling_step`: pure step rule `max(1, round(src_fps / fps))`). ffmpeg 8.1.3 uses `-fps_mode vfr` (no `-vsync`), 600 s timeout per video. `--overwrite` only deletes a frames dir holding the `.extract_frames` marker written by the CLI; outputs inside `--input` are refused (exit 2).
  Smoke (`--limit 3`): 49 frames, exit 0. Full run (`--overwrite`, 397 videos): exit 0, wall 672 s, processed 397 / failed 0 / skipped 0, 7279 frames (kept 7279, discarded 0: no black or bit-identical frames; min luma_mean 80.5, min diff_prev 0.754), flags none (thresholds null until calibration). Per split: train 5168, val 700, test 1411. `ml/datasets/interim/frames` = 854M (git-ignored). Commit `4c8c82d`.
- T3: tests written first. RED: `Ran 159 tests`, `FAILED (errors=2)` (the 2 new test modules fail to import: calibration modules missing). GREEN: `Ran 185 tests`, `OK` (157 existing + 28 new: allocation, stratified sampling and determinism, kept-only, judgment parsing, threshold fit incl. tie and null cases, CLI sample/fit, overwrite guard, `fit --write` only touching `flags`). Added `domain/calibration.py`, `application/calibrate.py`, `adapters/calibration_io.py`, `calibrate/` (CLI `sample`/`fit`); T1/T2 code unchanged except the package docstring. Threshold rule: midpoint cut maximizing balanced accuracy, ties to the cut that flags fewer frames; no positives → null. README `### extract/` section and pipeline row added.
  Real run `calibrate sample`: exit 0, 100 kept frames (seed 42) C1 41 / C2 59 (index: C1 3003, C2 4276), `ml/datasets/interim/calibration/calibration_sample.{csv,html}` (git-ignored). Thresholds still null: pending the user's judgments. Commit `3a21363`.
- T3b (user decisions 2026-10-20: the T3 sample held 23 test frames, and judging should happen in the browser). Tests written first. RED: `Ran 160 tests`, `FAILED (errors=3)` (test_calibration, test_calibrate_cli and the new test_review_server fail to import: `parse_splits`, `apply_judgment`, `review_server` missing). GREEN: `Ran 206 tests`, `OK`. `sample --splits` (default `train,val`; unknown name exits 2; splits and per-split counts in the summary); the static HTML grid is gone (a stale `calibration_sample.html` is removed only when `sample` replaces an existing CSV; the unused `sample --frames-dir` option was dropped). New `calibrate review`: `ThreadingHTTPServer` on 127.0.0.1 (`adapters/review_server.py` + inline `review_page.html`), judgments validated by domain `apply_judgment`/`normalize_judgment` and saved atomically (temp file + `os.replace`, columns and order kept, writes under a lock); frames served only by sample frame_id and only inside the frames dir.
  Real run `calibrate sample --overwrite`: exit 0, 100 kept frames (seed 42) C1 27 / C2 73, train 85 / val 15 / test 0; all judgments empty; stale HTML removed. Smoke `review --no-browser`: `/` 200 text/html, `/api/frames` 100 frames (0 judged), `/frames/<id>` 200 image/jpeg, `..%2F` traversal 404; SIGINT exits 0 with `stopped`. No judgment posted to the real sample.

- Calibration judging (2026-10-21): user judged all 100 frames in `calibrate review`: good 68, blurry 32 (C1: 26 good / 1 blurry; C2: 42 good / 31 blurry), no dark, no saturated. `calibrate fit` dry run (exit 0, config untouched): blurry `min_sharpness` 161.0575, TP 30 FP 43 FN 2, balanced accuracy 0.6526; dark and saturated null (no positives). Per-camera C2 alone is no better (best cut 161.06, BA 0.62): blurry sharpness 65-167, good 49-195, nearly full overlap. Likely cause: global Laplacian variance misses localized motion blur on the person while the static background stays sharp.

- Calibration decision (user, 2026-10-22): keep all three flags null (`min_sharpness`, `min_luma`, `max_saturated_pct`). The 161 blurry cut is not written: it would flag 43 of 68 good frames. `extract_config.json` unchanged, so no extract re-run is needed.

## Next step
Feature complete. Optional new scope: a motion-blur metric (sharpness only in the region that changes between frames). Push and PRs for the stage1 branches are user decisions.
