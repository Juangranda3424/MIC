# Feature: knife-dataset-integration

Integrate the US "Mock Attack" image dataset (`~/Descargas/Images`, 5149 jpg + VOC xml, CC BY-NC 4.0) into the curation pipeline so the model gets knife examples (and more firearms). Step by step: each step is shown to the user and approved before the next one.

## Specs
- S1 (L1): "ayudame aintegar el conjunto de cuchilos entonces pero dime primero que pasos vas a seguir, no  camnies nada aun"
- S2 (L2): "NO haga todo de golpe vamos paso a paso." — one step per task; stop and report after each; the next step only with the user's go-ahead.
- S3 (L4, step 1 design approved with "vamos entonces"): the pipeline accepts image sequences as input. Each Mock Attack segment (images named `<segment>_frame_<N>.jpg`) is one "video":
  - Profile gets `input_kind`: `"video"` (default; UCLM unchanged) or `"frames"`, plus a pattern that reads the segment id and frame number `N` from the file name, and declared fps (2).
  - `s00_register` with `"frames"`: no ffprobe; one manifest row per segment (camera, frame count, size, a hash of the set).
  - `s01_extract` with `"frames"`: no ffmpeg; images copied or linked to `frames/<segment>/`, same metrics as today, same `frames_index.csv` columns, `source_frame = N`, `t_s = N / fps`.
  - Raw images are read-only.
  - UCLM output is byte-identical to before (same `manifest.csv` and `frames_index.csv`).
  - Out of this step: VOC labels, split, per-segment category.
- S4 (L5, step 2 design approved with "listo, vamos con el paso 2"): profile `mock_attack.json` plus an optional profile key `default_category`:
  - `default_category` (null by default; must be a unified category): when no `category_resolution` step maps, `resolve_category` returns it as the category; `source_category` keeps the first non-blank raw candidate. Used for video and frames records. Profiles without it behave and serialize exactly as before.
  - `mock_attack.json`: `input_kind: frames` (`^(?P<segment>.+)_frame_(?P<frame>\d+)$`, `.jpg`, 2 fps), `name_regex` with camera, location = camera view (`Cam1`/`Cam5`/`Cam7`, via a lookahead) and subject = continuous recording window (`FromHH-MM-SSToHH-MM-SS`); the dataset has no location or person ids, and these keys keep consecutive segments of one recording together in the T5 split (option A, L6), `category_map` Handgun/Short_rifle -> `arma_de_fuego`, Knife -> `cuchillo`, `default_category` `arma_de_fuego`, `labels` null, acceptance 640x480 at 2 fps.
  - User clarification: box classes are renamed via `category_map`; the segment category is only an organizational tag; the dataset origin becomes a `dataset` column at the merge step T7, not a category.

## Tasks
- [x] T0 Step 0: license. Verified CC BY-NC 4.0, citation Salazar González et al., "Real-time gun detection in CCTV: An open problem", Neural Networks 2020, doi 10.1016/j.neunet.2020.09.013. No code.
- [x] T1 Step 1: image-sequence input for s00_register + s01_extract (S3). Route: delegated writer (context backstop) + independent verify (risk item 3: shared register/extract code). Branch `feat/knife-01-image-input`.
- [x] T2 Step 2: profile `mock_attack.json` (classes, per-segment category) (S4). Route: delegated writer (2+ non-trivial files), then inline profile fix (one file + one test) after the user chose option A.
- [ ] T3 Step 3: VOC import in s05 (+ spot-check knife boxes).
- [ ] T4 Step 4: redundancy on Mock Attack.
- [ ] T5 Step 5: group split (user decision).
- [ ] T6 Step 6: keep the UCLM frozen test unchanged.
- [ ] T7 Step 7: merge stage (UCLM + Mock Attack), `uclm_v1` untouched.
- [ ] T8 Step 8: quality report + export with both sources in the card.

## Progress / evidence
- T1: profile `input_kind` (`video` default | `frames`) + `frames` spec (filename pattern, extensions, fps), `labels` must be null with `frames`; video profiles serialize unchanged. Register: one row per segment, no ffprobe, `rel_path` = image folder, `sha256` = sha256 of the sorted per-image sha256 lines, `duration_s` = image count / fps, `codec` jpeg. Extract: `--profile` (default `uclm`, ffmpeg) picks `ImageSequenceExtractor` for frames: images copied (never hardlinked, so later writes cannot reach the raw data), `source_frame = N`, `t_s = N / fps`, gaps skipped. Tests: RED 575 entries (failures=11, errors=13) -> GREEN 584 OK. UCLM differential (new code, temp output): manifest `cmp` identical (397 accepted); full extract `cmp` identical (7279 frames). Mock Attack smoke (temp profile, temp manifest/assignment with all segments accepted/train): 20 segments, 5149 frames kept, 0 discarded, Cam1 607 / Cam5 1031 / Cam7 3511, sharpness 230.6-391.5, luma 94.4-112.5, 3m49s; raw folder unchanged. Independent verify: PASS on every S3 bullet (suite 584 OK, register cmp identical, extract `--limit 5` 81 rows 0 mismatches, raw read-only).
  Findings for next steps: with the existing rules a segment of a labeled category stays `pending_label` while `labels` is null, and the UCLM `min_fps` 15 would exclude 2 fps segments, so T2 must set acceptance and category and T3 (VOC) must land before extraction runs for real. Real missing frames: 30 in Cam7 Segment_13, 977 in Segment_8 (the Log counted runs). The `run` orchestrator does not pass `--profile` to s01 yet.
- T2 (branch `feat/knife-02-profile`, commit `feat(ml): agregar perfil mock_attack y categoría por defecto en register`): `default_category` in `common/profile.py` (validated, omitted from `to_dict` when null), `resolve_category(..., default_category=None)` fallback, threaded through both `build_manifest` record builders; `profiles/mock_attack.json`; `profiles/README.md` (profile table + key). Tests: RED 593 entries (errors=8) -> GREEN 593 OK (584 before). UCLM register with `--profile uclm` into a temp file: `cmp` identical to `ml/datasets/interim/manifest.csv` (397 accepted). Raw images still 5149.
  First real register (blank location/subject): 20 rows `arma_de_fuego` but all `excluded / missing_metadata`, because `evaluate_row` requires non-blank `camera_id`, `location_id` and `subject_id` (checked before resolution/fps). User chose option A (L6): fill them from the name. Fix: `name_regex` `^(?=(?P<location>Cam\d+))(?P<camera>Cam\d+)-(?P<subject>From\d{2}-\d{2}-\d{2}To\d{2}-\d{2}-\d{2}).*$`; RED `test_mock_attack_name_metadata` failures=3 -> GREEN; suite 594 OK. Real register: 20 rows, `arma_de_fuego` 20, `pending_label` 20, 0 excluded, 0 duplicates, 0 unparsed; locations Cam1 6 / Cam5 7 / Cam7 7; only 8 recording windows (Cam1 1, Cam7 1, Cam5 6), which limits the T5 group split. UCLM manifest `cmp` identical (writer run). Raw images still 5149.

## Log
- L1 (user, 2026-10-22): "lo dejamos asi entonces, ayudame aintegar el conjunto de cuchilos entonces pero dime primero que pasos vas a seguir, no  camnies nada aun"
- L2 (user): "NO haga todo de golpe vamos paso a paso."
- L3 (user, step 0): "Los autores permiten ese uso gratuitamente, citando su artículo, y publican los datos bajo CC BY-NC 4.0 — Atribución-NoComercial https://deepknowledge-us.github.io/US-Real-time-gun-detection-in-CCTV-An-open-problem-dataset/". Verified on the page; local counts match (Cam1 607 + Cam5 1031 + Cam7 3511 = 5149). Page says knives are only in the Unity synthetic set, but the local xml hold 210 Knife boxes (10 of 20 segments: Cam5 173, Cam7 24, Cam1 13), always next to Handgun/Short_rifle, so the whole dataset is imported.
- L4 (user): "vamos con el paso 1 entonces" then "vamos entonces" after the design. Facts: 20 segments, all 1920x1080; numbering starts at 1 (one Cam1 segment at 2); Cam7 Segment_13 has 10 gaps and Segment_8 140 gaps (frames removed by the authors); training goal is weapon vs no weapon (training code owned by the teammate, not touched).
- L5 (user): "listo, vamos con el paso 2" after the step 2 design (S4). Clarification: Handgun/Short_rifle -> `arma_de_fuego` and Knife -> `cuchillo` via `category_map`; the segment category is only an organizational tag; dataset origin will be a `dataset` column at T7. Writer finding: blank location/subject trip `missing_metadata` (T2 progress).
- L6 (user): "vamos con el A": location = camera view, subject = recording window, taken from the segment name.
