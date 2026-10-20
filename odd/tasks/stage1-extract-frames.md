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
- `ml/requirements.txt`, `ml/data_cleaning/README.md`, `docs/PROC/PROC-01-limpieza-datos.md`.

## Out of scope
Event-window densification, redundancy pruning (stage 2), anonymization (stage 3). Partner training code (`ml/scripts/train.py`) is not touched.

## Tasks
- [x] T1 Domain: per-frame metrics (Laplacian variance, mean luminance, % saturated pixels, mean abs diff vs previous frame), flag/discard rules, config model with validation. Add numpy + Pillow.
  Route: delegated writer (trigger: 2+ non-trivial files).
- [ ] T2 Adapters + application + CLI: read manifest + split assignment, extract with ffmpeg to `ml/datasets/interim/frames/<video_id>/`, write `frames_index.csv`, summary; run on the full dataset.
- [ ] T3 Calibration sample (100 random frames, fixed seed, CSV with empty `judgment` column) + docs (PROC-01 Paso 3, README).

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
- T1: tests written first. RED: `Ran 86 tests`, `FAILED (errors=3)` (the 3 new extract test modules fail to import: package missing). GREEN: `Ran 124 tests`, `OK` (83 existing + 41 new extract tests). Deps installed in `.venv`: numpy 2.5.4, Pillow 12.3.0 (kept inside the `Pillow>=10,<13` pin); `numpy>=2,<3` added to `ml/requirements.txt`.

## Next step
T2.
