# Feature: curation-pipeline-v2

## Objective
Turn `ml/data_cleaning/` into a reusable, folder-ordered curation project that runs the flow of FLUJO_CURACION_DATOS_YOLO.md (stages 0-11) for UCLM now, for the user's own recordings later, and for future datasets.

## Problem / why
Today stages 0-1 exist but dataset knowledge (class map, naming regex without take, min resolution/fps, label file convention) is hard-coded for UCLM, seven legacy scripts sit beside the new packages, and stages 2-10 are missing. The user wants one tool to clean any dataset and train more models.

## Decisions
- Numbered stage folders (user-confirmed 2026-10-20): `s00_register/`, `s00_split/`, `s01_extract/`, `s02_redundancy/`, `s05_import_labels/`, `s07_quality/`, `s08_materialize/`, `s10_export/`, plus `profiles/`, `common/`, `legacy/`, `run.py`; tests mirror the layout.
- Dataset specifics live in JSON profiles (`profiles/uclm.json`, `profiles/own_recordings.json`); JSON because PyYAML is not in `.venv`.
- Same layered pattern per stage (domain / application / adapters / cli), stdlib + numpy + Pillow, `unittest`.
- Export classes follow PROC-01: 0 `arma_de_fuego`, 1 `cuchillo`, 2 `objeto_no_peligroso`; `sin_objeto` = empty label file.
- UCLM labels are reused: COCO per frame, `image_id = source_frame + 1` (verified on all 279 labelled videos; max one box per frame).
- Work happens in worktree `~/Documentos/MIC-worktrees/curation-pipeline` so the user's checkout (running `calibrate review`) is not disturbed.
- License/consent is not tracked in the data; it is stated only in the final dataset document (user decision 2026-10-20).
- `docs/PROC/` is written by the user; agents never edit it. Partner code (`ml/scripts/`) is not touched.

## Not buildable now (recorded, not built)
- S3 anonymization: no face detector available offline (needs a new dependency or Colab). Until then exports contain faces: fine for experiments, not for delivery; the quality report must say so.
- S4 annotation guide: manual document by the team.
- S5b pseudo-labels / tracker, S6 out-of-fold label audit, S11 error mining: need a trained model.
- S9 augmentation: done by Ultralytics at train time; only its parameters are recorded.

## Tasks
- [x] T1 Restructure: rename `register`→`s00_register`, `split`→`s00_split`, `extract`→`s01_extract` (drop the `s00_register.py` shim), move legacy scripts to `legacy/`, mirror tests, update README. Pure move: all tests stay green. Route: delegated writer (trigger: 2+ non-trivial files). Commit `d9cf328`.
- [x] T2 Dataset profiles: move category map, name regex (add take `T`), video extensions, label file/format and min resolution/fps into `profiles/*.json`; register takes `--profile`; license/consent removed from the data (scope change). Route: delegated writer (trigger: 2+ non-trivial files).
- [ ] T3 `s02_redundancy`: per-video near-duplicate groups (pHash + MSE, reuse legacy `audit_duplicates.py` logic), keep one per group outside event windows, flag-don't-delete, report % per video, review sample of 30 pairs.
- [ ] T4 `s05_import_labels`: COCO label files → per-frame label table for kept frames, class names mapped through the profile.
- [ ] T5 `s07_quality`: `metrics.json` + HTML report (coverage per split/camera/location/category, lighting spread, box area and tiny boxes, box center heatmap, empty-label share, integrity, sufficiency gap, missing-anonymization warning); thresholds in config.
- [ ] T6 `s08_materialize`: build `train/val/test` from the index + labels; assert no group/hash in two splits, near-duplicates across splits reported, every class in every split.
- [ ] T7 `s10_export`: YOLO `images|labels/{train,val,test}`, `data.yaml`, `DATASET_CARD.md`, structural validation.
- [ ] T8 `run.py` + `pipeline.json`: run stages X..Y with one command from raw videos.

## Acceptance criteria
- Every stage runs as `python -m ml.data_cleaning.<stage>` and from `run.py`.
- A new dataset needs only a new profile (no code change) when its layout fits the conventions.
- All tests pass: `.venv/bin/python -m unittest discover -s ml/data_cleaning/tests -t .`

## Delivery
Strategy: ask-on-risk; forecast well over 400 lines. Chain strategy: stacked-to-main (same as stage 1), one PR per task, branches `feat/curation-0N-<name>` stacked on `feat/stage1-03-calibration-docs`.

## Progress / evidence
- T1 (branch `feat/curation-01-restructure`): `git mv` of `register/`→`s00_register/`, `split/`→`s00_split/`, `extract/`→`s01_extract/` (incl. `calibrate/`, `config/`, `review_page.html`) and `tests/{register,split,extract}`→`tests/{s00_register,s00_split,s01_extract}`; imports, docstrings and usage strings retargeted; package `PROJECT_ROOT = parents[3]` unchanged (same depth). Shim `s00_register.py` removed; its test moved to `tests/s00_register/test_package_api.py` and retargeted to the package API (split into 2 tests, no assertion dropped). Moved to `legacy/` (+ `legacy/README.md`): `audit_blurry.py`, `audit_duplicates.py`, `audit_negatives.py`, `audit_tiny_boxes.py`, `build_review_gallery.py`, `split_yolo_dataset.py`, `validate_dataset.py`; their `PROJECT_ROOT` moved from `parents[2]` to `parents[3]`. README gains a Layout section (planned folders marked). Tests: 206 OK before → 207 OK after. `--help` exits 0 for `s00_register`, `s00_split`, `s01_extract`, `s01_extract.calibrate`; legacy scripts `--help` 0 except `validate_dataset.py` (pre-existing: PyYAML not in `.venv`).

- T2 (branch `feat/curation-02-profiles`, stacked on `d9cf328`): new `common/` (`categories.py` with the unified categories, `profile.py` with frozen `DatasetProfile` + `LabelsSpec` + `Acceptance`, strict `from_dict`/`to_dict`, `load_profile(name_or_path)`); `profiles/uclm.json` (exact previous UCLM behavior), `profiles/own_recordings.json` (`AF|CU|ONP|SO`, `name_prefix` then `folder`, take `T\d{3}`, labels null), `profiles/README.md`. Register: domain functions take profile values as arguments (built-in defaults keep the old API), filesystem adapter takes extensions / generic stem / label file name, `build_manifest(..., profile=None)`, CLI `--profile` (default `uclm`, invalid profile exits 2), `--source`/`--name-regex` override it, new `take_id` column after `subject_id`. Scope change (user, same task): `license_or_consent` column, `--license` and the `missing_license` rule removed; profiles carry no license. Tests: RED 2 import errors (209 entries) → GREEN 245 OK, then after the license removal 242 OK (license tests deleted, 3 added). Real-data regression (uclm profile, 397 UCLM videos, temp output): same 397 rows in the same order, 0 differing cells on every shared column, only `take_id` added (blank) and `license_or_consent` removed, all 397 `accepted`; `s00_split` on that manifest exits 0 and its assignment equals the current `split_assignment.csv`. `s01_extract` reads only `video_id, rel_path, fps, status`.

## Next step
T3.
