# Data cleaning

Everything used to prepare and clean the dataset lives here. Training code stays in `ml/scripts/`.

Run everything from the repository root. Datasets and reports live under `ml/datasets/` (git-ignored).

## Layout

Stage folders are numbered in pipeline order (the number is the stage of the curation flow). Each stage runs as `python -m ml.data_cleaning.<folder>`.

```text
ml/data_cleaning/
├── s00_register/        stage 0: video manifest
├── s00_split/           stage 0: partition by group and test freeze
├── s01_extract/         stage 1: frames, technical flags, threshold calibration
├── s02_redundancy/      stage 2: near-duplicate groups per video, over-pruning review
├── s05_import_labels/   (planned) existing labels → per-frame label table
├── s07_quality/         (planned) quality metrics and HTML report
├── s08_materialize/     (planned) train/val/test from index + labels
├── s10_export/          (planned) YOLO export, data.yaml, dataset card
├── profiles/            per-dataset JSON profiles (see profiles/README.md)
├── common/              code shared by stages (categories, profile loader, CSV, splits, review server)
├── run.py               (planned) run stages X..Y with one command
├── legacy/              standalone scripts for the old weapons_yolo dataset
└── tests/               mirrors the stage folders
```

## Dataset profiles

Everything dataset-specific lives in a JSON profile under `profiles/`: video extensions, how the video id is built, the name regex (camera, location, subject, optional take), the raw-label → unified-category map and where the raw label is read from (folder and/or name prefix), the label file beside each video, and the acceptance minimums (resolution, fps). A new dataset only needs a new profile when its layout fits these conventions.

Select one with `--profile <name>` (a file in `profiles/`) or `--profile path/to/file.json`; the default is `uclm`. Shipped: `uclm`, `own_recordings`. Fields and how to add a dataset: [profiles/README.md](profiles/README.md).

License and consent are not tracked per video: they are stated only in the final dataset document (dataset card).

## Pipeline stages

| Module | Purpose |
|---|---|
| `s00_register/` (stage 0) | Build `manifest.csv` from videos (ffprobe fps/resolution/duration/codec, sha256, camera/location/subject/take, unified `category` plus raw `source_category`) with per-video `status` (accepted/pending_label/excluded) and `exclusion_reason`. |
| `s00_split/` (stage 0) | Assign every video to train/val/test by group and freeze the test set. |
| `s01_extract/` (stage 1) | Sample frames from every split video with ffmpeg, compute technical metrics per frame and write `frames_index.csv`. Flag, don't delete: blurry/dark/saturated frames are kept with flags; only black, frozen or corrupt frames are marked discarded. `s01_extract/calibrate` fits the flag thresholds from frames judged by hand. |
| `s02_redundancy/` (stage 2) | Group near-identical frames within each video (pHash + thumbnail MSE) and mark all but the sharpest as `redundant`, except inside event windows. Report-only by default (`apply: false`); `s02_redundancy.review` measures over-pruning on 30 pairs judged by hand. |

Run: `python -m ml.data_cleaning.s00_register --input <videos root> --output <manifest.csv> [--profile uclm]`
(`--environment` applies to every row of the run; `--source` and `--name-regex` override the profile.)

### `s00_register/` layout

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `categories.py` (raw label → unified category, resolution order; the categories themselves live in `common/categories.py`), `naming.py` (name regex, take), `criteria.py` (`evaluate_row` with the profile minimums), `video_record.py` (`VideoRecord`, `COLUMNS`). No I/O; profile values arrive as arguments. |
| `ports.py` | `VideoProbe` / `ProbeResult` contracts. |
| `adapters/` | I/O: `ffprobe_probe.py`, `filesystem.py` (scan by extension, sha256, video id, label file), `csv_manifest.py`. |
| `application/build_manifest.py` | Use case: scan → probe → dedup → status driven by a `DatasetProfile`, plus summary lines. |
| `cli.py`, `__main__.py` | Argument parsing, profile loading (`--profile`) and exit codes only. |

Tests mirror the layers under `tests/s00_register/`.

### `s00_split/` (stage 0: partition and test freeze)

Assigns every assignable video (`accepted` or `pending_label`) to train/val/test by group, before any labeling. `excluded` rows are skipped.

Run: `python -m ml.data_cleaning.s00_split [--manifest ml/datasets/interim/manifest.csv] [--config ml/data_cleaning/s00_split/config/split_groups.json] [--output ml/datasets/interim/split_assignment.csv] [--freeze | --unfreeze]`

Output columns: `video_id, sha256, category, location_id, subject_id, camera_id, split`.

Config (`s00_split/config/split_groups.json`, committed: it is the freeze record):

```json
{
  "group_key": "location_id",
  "groups": {"train": ["P1", "P3", "P5"], "val": ["P4"], "test": ["P2"]},
  "frozen_test": {"videos": [{"video_id": "...", "sha256": "..."}]}
}
```

The run fails (exit 1) when:
- a group in the manifest is not assigned in the config (new locations must be added explicitly);
- a group is listed in more than one split;
- a category present in the manifest is missing from any split;
- the same sha256 appears in more than one split;
- the test set differs from `frozen_test`.

Warnings only (known UCLM limitations): subjects shared across splits, cameras missing from a split.

Freeze workflow: `--freeze` stores the current test video ids and hashes in the config. Every later run must reproduce that exact test set. To change it on purpose, run `--unfreeze`, edit the config, then `--freeze` again, and commit the config.

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `config.py` (`SplitConfig`, validation), `assignment.py` (assignment, coverage, hash leakage, freeze check, warnings), `errors.py`. No I/O. |
| `adapters/` | I/O: `csv_io.py` (manifest in, assignment out), `json_config.py`. |
| `application/assign_splits.py` | Use case: assign → check → freeze/unfreeze, plus summary lines. |
| `cli.py`, `__main__.py` | Argument parsing and exit codes only. |

Tests mirror the layers under `tests/s00_split/`.

### `s01_extract/` (stage 1: frames and technical flags)

Samples every video that has a split (accepted rows of `manifest.csv` joined with `split_assignment.csv`) at a fixed fps, computes per-frame metrics and classifies each frame.

Run: `python -m ml.data_cleaning.s01_extract --input <raw videos root> [--manifest ml/datasets/interim/manifest.csv] [--assignment ml/datasets/interim/split_assignment.csv] [--config ml/data_cleaning/s01_extract/config/extract_config.json] [--frames-dir ml/datasets/interim/frames] [--index ml/datasets/interim/frames_index.csv] [--overwrite] [--limit N]`

Outputs:
- `ml/datasets/interim/frames/<video_id>/<video_id>_f<source_frame>.jpg` (the dir holds a `.extract_frames` marker; `--overwrite` only deletes a dir with that marker).
- `frames_index.csv` columns: `frame_id, video_id, split, category, location_id, camera_id, source_frame, t_s, rel_path, width, height, sharpness, luma_mean, saturated_pct, diff_prev, status, discard_reason, flags`. `rel_path` is relative to the frames dir; `flags` is `;`-joined.

Metrics: `sharpness` (Laplacian variance; it depends on resolution, so compare per camera), `luma_mean` (0..255), `saturated_pct` (% of pixels >= `saturation_value`), `diff_prev` (mean abs diff vs the previous sampled frame; empty on the first).

Config (`s01_extract/config/extract_config.json`):

```json
{
  "fps": 2.0,
  "jpeg_quality": 2,
  "saturation_value": 250,
  "discard": {"black_max_luma": 8.0, "frozen_max_diff": 0.0},
  "flags": {"min_sharpness": null, "min_luma": null, "max_saturated_pct": null}
}
```

Rule: flag, don't delete. The model must stay robust to blur and low light, and the test set must contain those conditions.
- Discard (`status=discarded`, file stays on disk): `black` when `luma_mean <= black_max_luma`; `frozen` when `diff_prev <= frozen_max_diff` (default 0.0: only bit-identical frames); `corrupt` when the frame cannot be decoded.
- Flag (frame kept): `blurry` when `sharpness < min_sharpness`; `dark` when `luma_mean < min_luma`; `saturated` when `saturated_pct > max_saturated_pct`. A `null` threshold disables the flag.

Exit codes: 0 ok; 1 a video failed or a config rule broke; 2 unreadable or invalid inputs, or unsafe output paths (outputs inside `--input`, non-empty frames dir without `--overwrite`).

Calibration of the flag thresholds (`python -m ml.data_cleaning.s01_extract.calibrate`):
1. `sample [--size 100] [--seed 42] [--splits train,val]`: draws kept frames from `frames_index.csv`, only from train and val by default (the test set must not tune anything; an unknown split name exits 2), stratified by `camera_id` in proportion to its frame count. Writes `ml/datasets/interim/calibration/calibration_sample.csv` (`frame_id, video_id, split, camera_id, rel_path, sharpness, luma_mean, saturated_pct, judgment`) with an empty `judgment` column. A sample that already holds a judgment is not replaced without `--overwrite` (exit 2).
2. `review [--port 8765] [--no-browser]`: starts a local server and opens the review page in the browser. The server only listens on `127.0.0.1`. One frame at a time, labelled with `frame_id` only (metrics are hidden so judging is not biased). Keys: `1` good (exclusive, jumps to the next frame), `2` blurry, `3` dark, `4` saturated (defects toggle and combine), `0` clear, `←`/`→` navigate, `N` next unjudged. Each change is saved to the CSV right away (atomic write; other columns and row order untouched) as `good`, or `blurry`, `dark`, `saturated` joined with `;`. Ctrl+C stops it; re-run to resume.
3. `fit`: per flag, proposes the cut point on its metric that maximizes balanced accuracy between frames judged with that defect and the rest (ties: the cut that flags fewer frames). Prints threshold, positives, TP/FP/FN, balanced accuracy and per-camera metric ranges. A defect nobody judged gets `null`. Empty or unknown judgments: exit 1 listing the frame_ids.
4. `fit --write`: stores the thresholds in the `flags` block of the config (other values untouched). Commit the config.
5. Re-run extract with `--overwrite` so the index carries the flags.

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `metrics.py` (`FrameMetrics`, `compute_metrics`), `rules.py` (keep/discard and flags), `config.py` (`ExtractConfig`, validation), `sampling.py` (frame step), `calibration.py` (split filter, stratified sample, judgment parsing/update, threshold fit), `errors.py`. No I/O. |
| `ports.py` | `FrameExtractor` / `FrameLoader` contracts. |
| `adapters/` | I/O: `ffmpeg_extractor.py`, `image_loader.py` (Pillow), `csv_io.py`, `json_config.py`, `calibration_io.py` (sample CSV atomic save, flags write), `review_server.py` + `review_page.html` (local review page). |
| `application/` | Use cases: `extract_frames.py` (plan → extract → classify → index rows, summary), `calibrate.py` (build sample, set judgment, fit flags, report lines). |
| `cli.py`, `__main__.py`, `calibrate/` | Argument parsing and exit codes only. |

Tests mirror the layers under `tests/s01_extract/`.

### `s02_redundancy/` (stage 2: near-duplicates per video)

Fixed cameras sampled at 2 fps produce runs of near-identical frames. This stage groups them within each video and keeps one per group, so they do not dominate training. Flag, don't delete: it only writes decisions; no file is removed.

Run: `python -m ml.data_cleaning.s02_redundancy [--index ml/datasets/interim/frames_index.csv] [--frames-dir ml/datasets/interim/frames] [--config ml/data_cleaning/s02_redundancy/config/redundancy_config.json] [--event-windows ml/datasets/interim/event_windows.csv] [--output ml/datasets/interim/redundancy_index.csv]`

Rule (per video, frames with status `kept` only, in `source_frame` order): a frame joins the current group when its pHash Hamming distance to the group representative is `<= max_hamming` AND the MSE between their gray thumbnails is `<= max_mse`; otherwise it starts a new group (a scene that comes back later is a new group). The representative is the sharpest member (`sharpness` from the frames index; ties: the earliest); every other member is `redundant` with reason `near_duplicate`.
- pHash: 64 bits, DCT of the frame downscaled to 32x32, 8x8 lowest frequencies above their median. Thumbnail MSE: gray 0..255 scale on `thumb_size` x `thumb_size`.
- Event windows: optional CSV `video_id,start_s,end_s` (`--event-windows`, or `ml/datasets/interim/event_windows.csv` when it exists). Frames whose `t_s` falls inside a window (bounds inclusive) are never redundant: the weapon is small and the gesture brief. UCLM has none, so nothing is protected and the summary says so.
- An unreadable frame is reported, stays alone in its own group and makes the run exit 1 (the index is still written).

Output `redundancy_index.csv`, one row per kept frame: `frame_id, video_id, split, group_id, representative_frame_id, is_representative, hamming_to_rep, mse_to_rep, in_event_window, redundant, reason, selected`. Booleans are `true`/`false`; `group_id` is `<video_id>_g<NNNN>`; distances are to the final representative.

Summary: frames, groups and redundant count/% overall and per split, the 10 videos with the highest redundant share, event-window status and whether `apply` is on.

Config (`s02_redundancy/config/redundancy_config.json`):

```json
{"max_hamming": 4, "max_mse": 25.0, "thumb_size": 128, "apply": false}
```

The thresholds come from `legacy/audit_duplicates.py` (Hamming 4; MSE on 128x128 gray: < 5 practically the same frame, 5..25 compression noise or minimal motion, > 25 similar in structure only). Validation is strict: unknown keys, booleans as numbers, `max_hamming` outside 0..64, negative `max_mse`, `thumb_size` outside 8..1024 or a non-boolean `apply` exit 1.

Report-only vs apply: with `apply: false` (default) every row keeps `selected=true` and downstream stages use every frame; the `redundant` column is only a measurement. The flow says measure before deciding, because over-pruning removes rare cases. Switch `apply` to `true` (then `selected=false` on redundant rows) only after the review below shows an acceptable over-pruning rate, re-run the stage and commit the config.

Exit codes: 0 ok; 1 an unreadable frame or a config rule broke; 2 unreadable or invalid inputs (missing file or column, bad JSON, invalid event windows).

Over-pruning review (`python -m ml.data_cleaning.s02_redundancy.review`, same shape as `s01_extract.calibrate`):
1. `sample [--size 30] [--seed 42] [--splits train,val] [--index ml/datasets/interim/redundancy_index.csv] [--output ml/datasets/interim/redundancy_review.csv] [--overwrite]`: draws redundant frames, train and val only by default (an unknown split exits 2). Writes `pair_id, frame_id, representative_frame_id, video_id, split, judgment` with an empty `judgment`. A review that already holds a judgment is not replaced without `--overwrite` (exit 2).
2. `serve [--frames-index ml/datasets/interim/frames_index.csv] [--frames-dir ml/datasets/interim/frames] [--port 8765] [--no-browser]`: local page on `127.0.0.1` only, the redundant frame beside its representative. Keys: `1` same (dropping it loses nothing), `2` different (it shows something the representative does not), `0` clear, `←`/`→` navigate, `N` next unjudged. Each judgment is saved to the CSV right away (atomic write). Ctrl+C stops it; re-run to resume.
3. `report`: over-pruning rate = pairs judged `different` / judged pairs. Invalid judgments exit 1 listing the pair ids.

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `phash.py` (DCT pHash, Hamming, thumbnail MSE), `grouping.py` (`FrameFeatures`, `group_frames`, `in_windows`), `config.py` (`RedundancyConfig`, validation), `review.py` (seeded pair sample, judgments, over-pruning report), `errors.py`. No I/O. |
| `ports.py` | `FeatureLoader` contract (pHash input + thumbnail per frame). |
| `adapters/` | I/O: `image_features.py` (Pillow), `json_config.py`, `event_windows.py`, `review_server.py` (pair store on top of `common/review_server.py`) + `review_page.html`. |
| `application/` | Use cases: `find_redundancy.py` (per-video grouping → index rows, summary), `review.py` (page items, report lines). |
| `cli.py`, `__main__.py`, `review/` | Argument parsing and exit codes only. |

Shared in `common/`: `csv_io.py` (required columns, atomic write), `splits.py` (split list parsing), `review_server.py` (localhost review server: page, items, images confined to the frames dir, judgment POST). `s01_extract` still has its own copies; it can move to these later.

Tests mirror the layers under `tests/s02_redundancy/`.

## Legacy audits and tools (`legacy/`)

Standalone scripts for the old `weapons_yolo` YOLO dataset, kept for reference and reuse; they are not part of the pipeline. Run them as `python ml/data_cleaning/legacy/<script>.py`.

| Script | Purpose |
|---|---|
| `audit_blurry.py` | Blur/brightness scores and contact sheets. |
| `audit_tiny_boxes.py` | Very small boxes. |
| `audit_duplicates.py` | Near-duplicates (pHash, then pixel MSE). |
| `audit_negatives.py` | Model-free triage of negatives by clip timeline. |
| `build_review_gallery.py` | HTML gallery to mark keep/delete and export decisions. |
| `split_yolo_dataset.py` | Split grouped by source video. |
| `validate_dataset.py` | Integrity check of the YOLO dataset. |

## Tests

`python3 -m unittest discover -s ml/data_cleaning/tests -t .`

Process log: `docs/PROC/PROC-01-limpieza-datos.md`. Task tracking: `odd/tasks/`.
