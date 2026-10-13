# Curation pipeline (MIC)

## Goal
Make the local data-cleaning flow reproducible and start from videos (stage 0 first), following `FLUJO_CURACION_DATOS_YOLO.md`. Future datasets will arrive as videos only.

## Constraints
- Raw videos and labels are read-only; every stage writes to a new folder and logs.
- Stdlib only (no pandas/pytest installed locally); `ffprobe` is available. Tests use `unittest`.
- Heavy inference stays in Colab.
- Technical artifacts in English; docs/PROC logs may stay Spanish.

## Verified facts
- Dataset naming `PAH1_C1_P1_V1_HB_3`: C = camera (C1 PTZ IP, C2 phone), P = location P1..P5, V = subject V1..V4 (user-provided; ranges verified on 398 videos, all match).
- Each source video folder has `video.mp4` + COCO `label.json` (license CC BY-NC 3.0, size, boxes). Future video-only datasets have no `label.json`.
- All 5 locations contain Handgun, Machine_Gun and No_Gun frames, so holding out a whole location is feasible.
- V is imbalanced: V1 262 videos, V2 86, V3 25, V4 25.
- Previous finding: video-grouped split still shares 5 physical scenes across splits (location leakage).

## Tasks
- [x] T1 `s00_register`: build `manifest.csv` (ffprobe + sha256, camera/location/subject from name, license from `label.json` when present, blank consent field for video-only sources).
  - Evidence: `python3 -m unittest discover -s ml/data_cleaning/tests -t .` -> 14 tests OK (RED observed first as import error). Real run: 398 videos (Handgun 141 / Machine_Gun 139 / No_Gun 118), locations P1..P5, 0 duplicates, 0 ffprobe failures.
  - Finding: 119 videos have no license (all 118 No_Gun have no `label.json`, plus 1 Handgun). `--strict` therefore fails on this dataset until license/consent are filled by a human.
  - Route: delegated direct (one writer; script + tests = 2 non-trivial files).
- [ ] T2 Frozen group split by `location_id` -> `split_assignment.csv`, with asserts (no group in two splits, no hash shared, every class in every split).
- [ ] T3 `s01_extract`: fixed-fps extraction, denser in event windows; recover logic from git history of `extract_frames.py`.
- [ ] T4 Flag instead of delete: audits write flags into `frames_index`.
- [ ] T5 Consolidated quality report (`quality_report`, `metrics.json`).
- [ ] T6 `pipeline.yaml` + `run.py` chaining the stages.

## Deferred
Anonymization, cross-validated label audit (Colab), pseudo-labeling, DVC.

## Open decisions
- Which location(s) become val/test (T2), and how to handle the V imbalance.

## Progress
Branch `feat/curation-pipeline` created from `feat/dataset-cleaning`. T1 done; next T2. Engram mirror pending (mem_save failed with multiple active sessions).
