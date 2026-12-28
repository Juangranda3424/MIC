# Data cleaning

Everything used to prepare and clean the dataset lives here. Training code stays in `ml/scripts/`.

Run everything from the repository root. Datasets and reports live under `ml/datasets/` (git-ignored).

## Quick start

One command runs every built stage, from the raw videos to the exported YOLO dataset:

```sh
python -m ml.data_cleaning.run --pipeline uclm              # all stages
python -m ml.data_cleaning.run --pipeline uclm --dry-run    # print the stage commands, run nothing
python -m ml.data_cleaning.run --pipeline uclm --from s07_quality --to s08_materialize
python -m ml.data_cleaning.run --pipeline uclm --from s01_extract --overwrite
```

- Stages run in a fixed order: `s00_register` → `s00_split` → `s01_extract` → `s02_redundancy` → `s05a_preannotate` → `s05r_review` (`export`) → `s05_import_labels` → `s07_quality` → `s08_materialize` → `s10_export`. The plan printed first also lists the flow stages that are not built (s03 anonymization, s04 guide, s05b pseudo-labels, s06 label audit, s09 augmentation, s11 error mining) as "not built — skipped" with the reason.
- ONP review pause (D2, L20): the optional pipeline key `onp_review` is an `s05r_review import` version folder. Without it, the run stops after `s05r_review export` (or before `s05_import_labels` when the range starts there) with status `paused_for_review` and exit 0, and prints the four steps to continue: review the batches of `<data_root>/review/cvat/<labels_version>` in CVAT, run `s05r_review import` by hand with the CVAT zips, set `onp_review` in the pipeline JSON, rerun with `--from s05_import_labels`. With it, `s05a_preannotate` and `s05r_review` are skipped and `s05_import_labels` gets `--reviewed-onp`. Set it only in your working copy and never commit it: the review folder is local, git-ignored data, so the shipped pipelines carry no `onp_review` (a test guards this) and a fresh clone still pauses for review; the folder used is recorded in the labels `meta.json` and the dataset card. A range that starts after `s05_import_labels` (e.g. `--from s07_quality`) does not pause and uses the existing labels. Outputs: `<data_root>/preannotations/<labels_version>/` and `<data_root>/review/cvat/<labels_version>/`; `s05a_preannotate` needs `ultralytics` (heavy run: about 2.5 h on CPU for UCLM).
- `--from` / `--to` select an inclusive range (an unknown or not-built stage name exits 2). The run stops at the first stage that exits non-zero and returns that code.
- `--overwrite` is forwarded only to the stages that accept it (`s01_extract`, `s05a_preannotate`, `s05r_review`, `s05_import_labels`, `s08_materialize`); the others replace their outputs on every run. Re-running extract on a filled frames dir needs it.
- `--dry-run` prints the exact `python -m ml.data_cleaning.<stage> ...` command of every selected stage and executes nothing.
- Human checkpoints are reminders, never automated and never failures: after `s01_extract`, when every extract flag threshold is `null`, it prints the `s01_extract.calibrate` commands; after `s02_redundancy`, when `apply` is `false`, it prints the `s02_redundancy.review` commands.
- Each real run writes `<data_root>/runs/<UTC timestamp>_<pipeline>.json`: stages run, argv, exit codes, durations, checkpoints, `onp_review`, run `status`, `paused_before` and skipped stages.

A pipeline file (`pipelines/<name>.json`, or `--pipeline path/to/file.json`) is validated strictly (unknown or missing keys exit 2; `description` is an optional free text):

```json
{
  "name": "uclm",
  "profile": "uclm",
  "raw_input": "ml/datasets/raw/Gun_Action_Recognition_Dataset",
  "data_root": "ml/datasets",
  "labels_version": "v1",
  "dataset_name": "uclm_v1",
  "card_config": "uclm",
  "extra_args": {"s07_quality": ["--image-metrics"]}
}
```

`profile` and `card_config` are names (`profiles/<name>.json`, `s10_export/config/<name>_card.json`) or paths; relative paths are taken from the repository root. `data_root` defaults to `ml/datasets`, and every stage path is derived from it with the stage defaults: `interim/{manifest.csv, split_assignment.csv, frames/, frames_index.csv, redundancy_index.csv}`, `labels/<labels_version>/`, `reports/<labels_version>/`, `processed/<dataset_name>/`. `extra_args` (optional) are appended verbatim to a stage's arguments, after the derived ones, so they can also override them (argparse keeps the last value), e.g. `"s00_split": ["--config", "path/to/split_groups.json"]`. Stage configs (split groups, extract, redundancy, gates, materialize) are the stage defaults unless overridden that way. Shipped: `uclm` (raw videos expected in the git-ignored `ml/datasets/raw/Gun_Action_Recognition_Dataset`), `mock_attack` (see below) and `own_recordings` (its `raw_input` is an `EDIT_ME` placeholder; own `data_root` `ml/datasets/own_recordings` and its own split config `s00_split/config/split_groups_own_recordings.json`; the weapons are labelled in the CVAT review, the profile has no native labels). `onp_review` (optional, a non-empty path, relative to the repository root when relative) is the `s05r_review import` version folder; no shipped pipeline sets it yet (see the ONP review pause above). `--raw-input DIR` replaces `raw_input` for one run without editing the file, e.g. `python -m ml.data_cleaning.run --pipeline uclm --raw-input ~/Downloads/Gun_Action_Recognition_Dataset`.

The `--profile` of the pipeline is passed to `s00_register`, `s01_extract` (it picks the video or image-sequence extractor) and `s05_import_labels`.

`mock_attack` (US Real-time gun detection in CCTV, Mock Attack subset; image sequences with VOC xml) runs isolated under its own `data_root`, `ml/datasets/mock_attack`, so its `interim/`, `labels/`, `reports/`, `processed/mock_attack_v1/` and `runs/` never overwrite the UCLM outputs under `ml/datasets`. Its `extra_args` give `s00_split` the frozen `split_groups_mock_attack.json`, `s02_redundancy` `redundancy_config_mock_attack.json`, `s07_quality` `quality_gates_train_only.json` and `s08_materialize` `materialize_config_train_only.json` (repository-relative, so run from the repository root). Mock Attack keeps its train, val and test splits, but its reviewed non-dangerous objects fall in train and test only (no box in val), so the per-dataset `class_in_every_split` gate and class coverage are relaxed with the train-only configs. Run it with `--to s08_materialize` and merge `processed/mock_attack_v1` with `s08b_merge`, which always requires every class in every split on the union; it is never exported alone (`s10_export` would refuse a class missing from a split). `raw_input` is the git-ignored `ml/datasets/mock_attack/raw/Images`; with the images elsewhere use `--raw-input`, e.g. `python -m ml.data_cleaning.run --pipeline mock_attack --raw-input ~/Descargas/Images`.

`sohas` (Sohas weapon detection, University of Granada; close-up images with VOC xml, not CCTV) is **train only** and runs isolated under `ml/datasets/sohas`. The source keeps the xml in `annotations*/xmls/`, so stage the images and their xml side by side in the git-ignored `raw_input` with hardlinks (no extra space; same filesystem), from the downloaded `Sohas_weapon-Detection` folder:

```bash
S="<download>/OD-WeaponDetection-master/Weapons and similar handled objects/Sohas_weapon-Detection"
D=ml/datasets/sohas/raw/Images; mkdir -p "$D"
for p in images:annotations images_test:annotations_test; do i=${p%%:*}; a=${p#*:}
  for f in "$S/$i"/*; do b=$(basename "$f"); ln -f "$f" "$D/$b"; ln -f "$S/$a/xmls/${b%.*}.xml" "$D/${b%.*}.xml"; done
done
```

Its `extra_args` give `s00_split` the train-only `split_groups_sohas.json` (every segment in train, `require_category_coverage: false`), `s02_redundancy` `redundancy_config_sohas.json` (same as Mock Attack), `s07_quality` `quality_gates_train_only.json` (without `no_empty_split` and `class_in_every_split`) and `s08_materialize` `materialize_config_train_only.json` (`require_class_coverage: false`). `s05a_preannotate` gets `--profile sohas --input --manifest` so the hand-labelled `smartphone`, `monedero`, `tarjeta` and `billete` boxes are preloaded in the CVAT batches. Run it with `--to s08_materialize` and merge `processed/sohas_v1` into the CCTV datasets with `s08b_merge`; it is never exported alone. The source repository ships 83 xml without their image (withheld for anonymization): they are not staged.

Add a dataset: (1) a profile in `profiles/` ([profiles/README.md](profiles/README.md)), (2) a card config in `s10_export/config/<name>_card.json`, (3) a pipeline file in `pipelines/<name>.json`; then `python -m ml.data_cleaning.run --pipeline <name> --dry-run`.

## Layout

Stage folders are numbered in pipeline order (the number is the stage of the curation flow). Each stage runs as `python -m ml.data_cleaning.<folder>`.

```text
ml/data_cleaning/
├── s00_register/        stage 0: video manifest
├── s00_split/           stage 0: partition by group and test freeze
├── s01_extract/         stage 1: frames, technical flags, threshold calibration
├── s02_redundancy/      stage 2: near-duplicate groups per video, over-pruning review
├── s05a_preannotate/    stage 5a: objeto_no_peligroso box proposals (YOLO COCO + YOLOE) for human review
├── s05r_review/         stage 5r: proposals ↔ CVAT review batches, reviewed boxes and review status
├── s05_import_labels/   stage 5 (import half): existing label files → per-frame labels and boxes
├── s06_onp_inventory/   stage 6: reviewed non-dangerous objects per object x split x dataset, gaps to record
├── s06b_detector_recall/ stage 6b: detector recall per object on the reviewed sample, SAM 3 fallback list
├── s07_quality/         stage 7: quality metrics, gates and HTML report before training
├── s08_materialize/     stage 8: train/val/test (Ultralytics layout) with leakage checks
├── s08b_merge/          stage 8b: merge several s08 datasets (hardlinks) with combined leakage checks
├── s10_export/          stage 10: validated export with data.yaml, dataset card, checksums
├── profiles/            per-dataset JSON profiles (see profiles/README.md)
├── recording_plan/      own recordings plan: scenes, cameras, locations and the 152-take shot list
├── common/              code shared by stages (categories, non-dangerous objects, profile loader, CSV, splits, review server)
├── pipelines/          per-dataset pipeline files for the orchestrator
├── run/                orchestrator: run stages X..Y with one command (`python -m ml.data_cleaning.run`)
├── legacy/              standalone scripts for the old weapons_yolo dataset
└── tests/               mirrors the stage folders
```

## Dataset profiles

Everything dataset-specific lives in a JSON profile under `profiles/`: video extensions, how the video id is built, the name regex (camera, location, subject, optional take), the raw-label → unified-category map and where the raw label is read from (folder and/or name prefix), the label file beside each video (with its frame id offset and box coordinate space), and the acceptance minimums (resolution, fps). A new dataset only needs a new profile when its layout fits these conventions.

The model detects only handguns and knives. A profile lists the labels to remove in `excluded_labels` (`uclm`: `Machine_Gun`, `Short_rifle`; `mock_attack`: `Short_rifle`; reason `long_firearm`): videos with such a label are excluded at `s00_register`, frames with such a box at `s05_import_labels`, and none of them reaches the dataset, not even as background ([profiles/README.md](profiles/README.md), "Excluded data").

Select one with `--profile <name>` (a file in `profiles/`) or `--profile path/to/file.json`; the default is `uclm`. Shipped: `uclm`, `mock_attack`, `own_recordings`, `sohas`. Fields and how to add a dataset: [profiles/README.md](profiles/README.md). What to record for `own_recordings` and the file name of every take: [recording_plan/README.md](recording_plan/README.md).

License and consent are not tracked per video: they are stated only in the final dataset document (dataset card).

## Pipeline stages

| Module | Purpose |
|---|---|
| `s00_register/` (stage 0) | Build `manifest.csv` from videos (ffprobe fps/resolution/duration/codec, sha256, camera/location/subject/take, unified `category` plus raw `source_category`) with per-video `status` (accepted/pending_label/excluded) and `exclusion_reason` (`long_firearm` for excluded labels). |
| `s00_split/` (stage 0) | Assign every video to train/val/test by group and freeze the test set. |
| `s01_extract/` (stage 1) | Sample frames from every split video with ffmpeg, compute technical metrics per frame and write `frames_index.csv`. Flag, don't delete: blurry/dark/saturated frames are kept with flags; only black, frozen or corrupt frames are marked discarded. `s01_extract/calibrate` fits the flag thresholds from frames judged by hand. |
| `s02_redundancy/` (stage 2) | Group near-identical frames within each video (pHash + thumbnail MSE) and mark all but the sharpest as `redundant`, except inside event windows. Report-only by default (`apply: false`); `s02_redundancy.review` measures over-pruning on 30 pairs judged by hand. |
| `s05a_preannotate/` (stage 5a) | Propose `objeto_no_peligroso` boxes on the kept (and selected) frames with YOLO COCO and YOLOE, one detector per object of `common/onp_objects.py`, and write a versioned proposal set (`proposals.csv`, `frames.csv`, `proposals_coco.json`, `meta.json`) for human review. Not read by any later stage yet and not run by `run/`. |
| `s05r_review/` (stage 5r) | Exchange the s05a proposals with CVAT for the mandatory human review (S5): `export` splits one proposal version into CVAT review batches (flat images + COCO 1.0 `instances_default.json`, `labels.json`, `batches.csv`), `import` turns the CVAT COCO exports of reviewed batches into `reviewed_boxes.csv` and a per-frame `review_status.csv`, read by `s05_import_labels --reviewed-onp`. `run/` runs `export` and pauses for the review; `import` is run by hand (it needs the CVAT zips). |
| `s05_import_labels/` (stage 5, import half) | Read the dataset's own label files (UCLM: COCO `label.json` beside each video) for every kept frame and write a versioned label table: `frames.csv` (label state per frame), `boxes.csv` (boxes in frame pixels, unified class) and `meta.json`. Pseudo-labelling / tracking (stage 5b) needs a trained model and is not built. |
| `s06_onp_inventory/` (stage 6) | Count the reviewed `objeto_no_peligroso` boxes of one or more label versions per object of `common/onp_objects.py`, split and dataset (every object listed, zeros included) and report the cells below the per-split minimum as gaps, so the own recordings (`recording_plan/`) complement the public datasets. Writes `inventory.csv`, `gaps.csv`, `meta.json`. Cross-dataset and read-only: not run by `run/`. |
| `s06b_detector_recall/` (stage 6b) | Measure the recall of one pre-annotation detector (default `yoloe`) per object on the reviewed sample (first 50 reviewed frames holding the object, IoU >= 0.5 one-to-one matching) and decide `sam3_fallback` below 50 % (D4), `ok`, or `insufficient_sample`; prints the objects to route to SAM 3 in the s05a config. |
| `s07_quality/` (stage 7) | Quality report before training: coverage per split / camera / location / subject, class sufficiency vs Ultralytics guidance, background share, box area, tiny boxes and centre heatmaps, lighting spread, optional background complexity, integrity and process status. Writes `metrics.json` + a self-contained `quality_report.html`; stops (exit 1) when a blocking gate in `config/quality_gates.json` fails. |
| `s08_materialize/` (stage 8) | Build `images/{train,val,test}` and `labels/{train,val,test}` from the split assignment (kept, selected, labelled frames only; YOLO labels with the `common/categories.py` class order; hardlinks by default) plus `materialized_index.csv`, and check leakage: video/location in one split and no identical file across splits (blocking), subject/camera across splits and cross-split pHash near-duplicates (warning), every class in every split (blocking). `--check-only` checks without writing. |
| `s08b_merge/` (stage 8b) | Merge several finished `s08_materialize` outputs (each keeps its own curation and split) into one tree of hardlinks, with a `dataset` column in `materialized_index.csv`; refuses unfinished or failed inputs, different classes, `frame_id` / file-name collisions and a failed combined leakage check. Not run by `run/`: run it by hand after each source's s08, then `s10_export`. |
| `s10_export/` (stage 10) | Validate a materialized dataset (labels for every image and vice versa, YOLO lines in range, no empty split, classes in every split, readable images, index matches the tree) and write `data.yaml`, `DATASET_CARD.md` (license, consent, uses and limitations from a card config + counts, capture conditions, excluded videos and frames, config hashes, quality gates and leakage), `checksums.sha256` and `export_meta.json`. Warns on every `TODO` card field and when images are not anonymized. `--check-only` validates without writing. |
| `run/` (orchestrator) | Run the built stages in order from one pipeline file (see Quick start): derived paths, `--from`/`--to`, `--dry-run`, `--overwrite` forwarding, stop at the first failure, human checkpoint reminders and a run log under `<data_root>/runs/`. `pipeline.py` (config, stage order, paths, argv), `orchestrator.py` (execution, checkpoints, log), `cli.py`. Tests under `tests/run/`. |

Run: `python -m ml.data_cleaning.s00_register --input <videos root> --output <manifest.csv> [--profile uclm]`
(`--environment` applies to every row of the run; `--source` and `--name-regex` override the profile.)

Image sequences: with a profile whose `input_kind` is `frames` (see [profiles/README.md](profiles/README.md)) the input is a folder of images named like `<segment>_frame_<N>.jpg` and no ffprobe runs. Each segment becomes one manifest row with the same columns: `video_id` = segment id, `rel_path` = folder that holds its images relative to `--input` (`.` for a flat folder), `fps` = the profile's declared `frames.fps`, `width`/`height` from the first image (a different size in the set is warned on stderr), `duration_s` = image count / fps, `codec` = image format (`jpeg`), `sha256` = sha256 over the sorted per-image sha256 hex digests, one per line (independent of file names and order). Category resolution and acceptance rules are the same as for videos: a flat folder has no top-level folder, so the category comes from the name prefix only and an unmapped prefix gives `excluded` / `unknown_category`. Images whose name does not match `frames.file_regex` are warned and ignored; an unreadable image makes its segment `unreadable`. `has_label_json` is always `false`.

Declared object per take (S12, T9): `--take-objects <csv>` (own recordings) reads `take_id` and `object_used` from a take table (the filled `recording_plan/shot_list.csv`) and appends the column `onp_object` to the manifest: the declared object key for `objeto_no_peligroso` videos, blank otherwise. An unknown key, a repeated take, an object on a non-ONP take or an ONP take without an object exits 2 with every error and writes nothing. Without the flag the manifest is unchanged (no `onp_object` column). The summary adds `by onp_object: {...}`.

### `s00_register/` layout

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `categories.py` (raw label → unified category, resolution order; the categories themselves live in `common/categories.py`), `naming.py` (name regex, take), `criteria.py` (`evaluate_row` with the profile minimums), `video_record.py` (`VideoRecord`, `COLUMNS`). No I/O; profile values arrive as arguments. |
| `ports.py` | `VideoProbe` / `FrameSetProbe` / `ProbeResult` contracts. |
| `adapters/` | I/O: `ffprobe_probe.py`, `image_probe.py` (Pillow headers of an image set), `filesystem.py` (scan by extension, sha256, video id, label file, image sets and set hash), `csv_manifest.py`. |
| `application/build_manifest.py` | Use case: scan → probe → dedup → status driven by a `DatasetProfile` (videos or image segments), plus summary lines. |
| `cli.py`, `__main__.py` | Argument parsing, profile loading (`--profile`) and exit codes only. |

Tests mirror the layers under `tests/s00_register/`.

### `s00_split/` (stage 0: partition and test freeze)

Assigns every assignable video (`accepted` or `pending_label`) to train/val/test by group, before any labeling. `excluded` rows are skipped.

Run: `python -m ml.data_cleaning.s00_split [--manifest ml/datasets/interim/manifest.csv] [--config ml/data_cleaning/s00_split/config/split_groups.json] [--output ml/datasets/interim/split_assignment.csv] [--freeze | --unfreeze]`

Output columns: `video_id, sha256, category, location_id, subject_id, camera_id, split`. The summary lists the excluded videos by reason.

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
- the test set differs from `frozen_test` (frozen videos that the manifest now excludes are named with their reason; the freeze is never relaxed automatically).

Warnings only (known UCLM limitations): subjects shared across splits, cameras missing from a split.

Mock Attack has its own frozen config, `s00_split/config/split_groups_mock_attack.json` (pass it with `--config`): `location_id` is the camera view, so each camera lands in one split: train `Cam5` (173 of the 210 knife boxes, counted before exclusions), val `Cam1`, test `Cam7` (7 segments frozen). The camera warnings are expected there. The UCLM config is unchanged, but its frozen test was taken before long firearms were excluded: 33 of its 68 videos are `Machine_Gun`, so `s00_split` fails on UCLM until the test set is frozen again with the workflow below. The Mock Attack frozen test is video-level and still holds.

Own recordings have `s00_split/config/split_groups_own_recordings.json`: the group is the location, `P001` and `P002` train, `P003` val, `P004` test (see `recording_plan/README.md`), and `pipelines/own_recordings.json` passes it with `--config`. `frozen_test` is null until the first real run; then run `--freeze` and commit the config.

Freeze workflow: `--freeze` stores the current test video ids and hashes in the config. Every later run must reproduce that exact test set. To change it on purpose, run `--unfreeze`, edit the config, then `--freeze` again, and commit the config.

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `config.py` (`SplitConfig`, validation), `assignment.py` (assignment, coverage, hash leakage, freeze check, warnings), `errors.py`. No I/O. |
| `adapters/` | I/O: `csv_io.py` (manifest in, assignment out), `json_config.py`. |
| `application/assign_splits.py` | Use case: assign → check → freeze/unfreeze, plus summary lines. |
| `cli.py`, `__main__.py` | Argument parsing and exit codes only. |

Tests mirror the layers under `tests/s00_split/`.

**Train-only datasets (opt-in).** A dataset that must only feed `train` (for example Sohas, whose close-up frames are not CCTV; `val` and `test` stay CCTV) is declared per stage. In the `s00_split` config set `"require_category_coverage": false` and leave `val` and `test` empty (`"val": [], "test": []`). This skips only the check that every category appears in all three splits; unassigned groups, sha256 leakage and the frozen test still apply. In the `s08_materialize` config set `"require_class_coverage": false`; `class_coverage` then passes as "not required" while a dataset with no boxes still fails. For `s07_quality`, run with a gates config that omits `no_empty_split` and `class_in_every_split`. A train-only dataset is not exported alone: `s10_export` still rejects empty splits. Merge it with `s08b_merge` into a CCTV dataset and export the merged tree. `s08b_merge` always requires full class coverage on the union, whatever its `--config` says.

### `s01_extract/` (stage 1: frames and technical flags)

Samples every video that has a split (accepted rows of `manifest.csv` joined with `split_assignment.csv`) at a fixed fps, computes per-frame metrics and classifies each frame.

Run: `python -m ml.data_cleaning.s01_extract --input <raw videos root> [--manifest ml/datasets/interim/manifest.csv] [--assignment ml/datasets/interim/split_assignment.csv] [--config ml/data_cleaning/s01_extract/config/extract_config.json] [--frames-dir ml/datasets/interim/frames] [--index ml/datasets/interim/frames_index.csv] [--profile uclm] [--overwrite] [--limit N]`

`--profile` (default `uclm`) picks the extractor from the profile's `input_kind`: `video` samples each video with ffmpeg; `frames` (image sequences) runs no ffmpeg and copies (never links) the images of each segment from the folder in the manifest `rel_path` to `frames/<segment>/<segment>_f<N>.<ext>`, without re-encoding (`jpeg_quality` does not apply). For images, `source_frame` is the frame number `N` from the file name, `t_s = N / fps` (manifest fps = declared fps), the sampling step counts the images present (gaps in the numbering are skipped) and `diff_prev` compares with the previous available image of the same segment. Metrics, discard/flag rules and the index columns are the same.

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
| `adapters/` | I/O: `ffmpeg_extractor.py`, `image_sequence.py` (copies the images of a segment for `input_kind: frames`), `image_loader.py` (Pillow), `csv_io.py`, `json_config.py`, `calibration_io.py` (sample CSV atomic save, flags write), `review_server.py` + `review_page.html` (local review page). |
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

Mock Attack (`profiles/mock_attack.json`) has its own config, `s02_redundancy/config/redundancy_config_mock_attack.json` (`max_mse` 1.2, `apply: true`); pass it with `--config`. Its 2 fps fixed cameras give near-empty pairs with MSE below 1.5 when nothing changes, while every pair judged different had MSE 4.5 or more, so the default 25 pruned real changes (43.3% over-pruning on 30 pairs). UCLM keeps the default config.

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

Shared in `common/`: `onp_objects.py` (the closed list of 14 `objeto_no_peligroso` objects (the 13 of PROC-01 plus `billete`, labelled in Sohas): subtype key, the weapon it resembles, pre-annotation detector `coco` or `yoloe` and its English query), `csv_io.py` (required columns, atomic write), `splits.py` (split list parsing), `review_server.py` (localhost review server: page, items, images confined to the frames dir, judgment POST). `s01_extract` still has its own copies; it can move to these later.

Tests mirror the layers under `tests/s02_redundancy/`.

### `s05a_preannotate/` (stage 5a, pre-annotation proposals)

Every dataset (UCLM, Mock Attack, own recordings) must have every instance of the 14 non-dangerous objects labelled, held or not (PROC-01). This stage proposes those boxes so the human reviewer corrects instead of drawing from scratch. Its outputs are proposals for human review: no later stage reads them yet (the review exchange and the `s05_import_labels` second source are tasks T3/T4), and `run/` does not run it (T6).

Run: `python -m ml.data_cleaning.s05a_preannotate [--index ml/datasets/interim/frames_index.csv] [--frames-dir ml/datasets/interim/frames] [--redundancy ml/datasets/interim/redundancy_index.csv] [--config ml/data_cleaning/s05a_preannotate/config/preannotate_config.json] [--output-dir ml/datasets/preannotations] [--version v1] [--overwrite] [--limit N]`

Rule:
- Frames: status `kept` in `frames_index.csv`, index order; with `--redundancy`, only rows with `selected=true` (a kept frame missing from it exits 2). `--limit N` takes the first N (trial runs).
- Every configured detector runs on every frame. `coco`: a YOLO model pretrained on COCO, filtered to the COCO class ids of `cell phone`, `bottle`, `remote`, `hair drier`, `umbrella`. `yoloe`: YOLOE prompted (`set_classes`) with the English text of the other 8 objects. Queries come from `common/onp_objects.py`.
- Each detection is remapped to `objeto_no_peligroso` and keeps its object key (`celular`, `llaves`, ...) as subtype; a query outside the detector's objects or a non-finite value is an error (exit 2). Detections below `confidence` are dropped (equal is kept); boxes are clipped to the frame and dropped when their area is below 1 px² after clipping.
- A frame a detector cannot read is `unreadable`: no proposals, listed on stderr, exit 1 (outputs still written).

Outputs in `<output-dir>/<version>/` (an existing version is not replaced without `--overwrite`; the version name is letters, digits, `.`, `_`, `-`; nothing is ever written inside `--frames-dir`):
- `proposals.csv`: `proposal_id, frame_id, video_id, split, class_name, object, detector, query, confidence, x_min, y_min, width, height, img_width, img_height`. `proposal_id` is `p000001`...; confidence 4 decimals; pixels in the extracted frame, top-left origin, 2 decimals.
- `frames.csv`: `frame_id, video_id, split, rel_path, width, height, proposal_count, status` (`ok` or `unreadable`), one row per processed frame, so a frame with 0 proposals is distinguishable from one never processed.
- `proposals_coco.json`: COCO detection document for review tools: one category per object (ids in list order, `celular` = 1, supercategory `objeto_no_peligroso`), one image per processed frame (`file_name` = `rel_path`, plus `frame_id`), annotations with `bbox` `[x, y, w, h]`, `area`, `score` and `detector`.
- `meta.json`: version, `created_at` (UTC ISO), `inputs` (index, frames dir, redundancy, limit), `config`, `detectors` (per detector: weights, `weights_sha256` of the local checkpoint or null, ultralytics version, queries, COCO class filter) and `counts` (frames, unreadable, proposals by object / detector, frames by split, dropped below confidence / under 1 px², not selected).

Summary: frames, proposals per object and detector, per split, dropped and not-selected counts, unreadable frames. Progress every 100 frames on stderr.

Exit codes: 0 ok; 1 unreadable frames (outputs still written); 2 invalid inputs or config (missing file or column, bad JSON, a kept frame missing from the redundancy index), detector errors (`ultralytics` not installed, weights that do not load, a failed inference such as CUDA out of memory, a bad detection), unsafe or existing output version. With exit 2 nothing is written. Models are loaded only after the config, the inputs and the output target pass their checks.

Config (`s05a_preannotate/config/preannotate_config.json`), every key required, unknown keys rejected:

```json
{"confidence": 0.25, "imgsz": 640, "device": null,
 "detectors": {"coco": {"weights": "yolo26l.pt"}, "yoloe": {"weights": "yoloe-26l-seg.pt"}}}
```

| Key | Rule |
|---|---|
| `confidence` | number, 0 < c < 1: passed to the model and applied to every detection |
| `imgsz` | positive integer, inference size |
| `device` | ultralytics device string (`"cpu"`, `"0"`) or `null` for its default |
| `detectors` | non-empty object with `coco`, `yoloe` and/or `sam3`; `coco` and `yoloe` exactly `{"weights": "<file or model name>"}`, `sam3` exactly `{"weights": "<path to sam3.pt>", "objects": [...]}` |

SAM 3 fallback (S4, T7a): the optional `sam3` entry routes YOLOE objects to SAM 3 with the same text query. `objects` is a non-empty list of unique object keys whose catalog detector is `yoloe` (from `s06b_detector_recall`'s `sam3 objects:` line); they are removed from the YOLOE prompts, and a YOLOE entry left without objects is rejected (configure only `sam3`). Proposals carry detector `sam3` and the object's query; `meta.json` records its weights, `weights_sha256`, queries and that `imgsz` is not passed (SAM 3 uses its own square input). `sam3.pt` is **not downloaded by ultralytics**: obtain it by hand and give its path; a missing file exits 2 before any frame is processed. The shipped config has no `sam3` entry.

```json
{"confidence": 0.25, "imgsz": 640, "device": null,
 "detectors": {"coco": {"weights": "yolo26l.pt"}, "yoloe": {"weights": "yoloe-26l-seg.pt"},
               "sam3": {"weights": "ml/models/sam3.pt", "objects": ["escoba", "tripode"]}}}
```

The weights, `confidence` and `imgsz` defaults are an open decision (D5 in `odd/tasks/onp-preannotation.md`): confirm them before a real run. A bare model name is downloaded by ultralytics; its `weights_sha256` is recorded once the checkpoint is a local file.

Runtime: `ultralytics` (with `torch`) is optional and imported only by `adapters/ultralytics_detectors.py`; every other stage and the tests run without it. `ml/.venv` (the training environment) already has it (8.4.189), so a real run is `ml/.venv/bin/python -m ml.data_cleaning.s05a_preannotate ...` from the repository root; with a Python that lacks it the stage exits 2 with that hint. Weights given by name (`yolo26l.pt`) are downloaded by ultralytics on first use; YOLOE also downloads its text encoder on the first `set_classes`, so the first run needs network. SAM 3 (`sam3` entry) is loaded through `ultralytics.models.sam.SAM3SemanticPredictor`; the adapter decodes each frame itself, because ultralytics only warns on an unreadable path and would reuse the previous frame.

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `proposals.py` (`Detection`, `Proposal`, `to_proposal`: remap, confidence filter, clip, area drop), `config.py` (`PreannotateConfig`, strict validation), `errors.py`. No I/O. |
| `ports.py` | `Detector` contract (`name`, `info`, `detect(image)` → pixel xyxy detections) and `DetectorFactory`. |
| `adapters/` | I/O: `ultralytics_detectors.py` (lazy `ultralytics` import, YOLO COCO with class filter, YOLOE with text prompts, weights hash), `json_config.py`, `output_store.py` (version folder checks, atomic CSV / JSON writes). |
| `application/preannotate.py` | Use case: selected frames → proposal and frame rows, COCO document, summary lines, `meta.json` content. |
| `cli.py`, `__main__.py` | Argument parsing and exit codes only. |

Tests mirror the layers under `tests/s05a_preannotate/` and use a fake detector.

Native ONP proposals (S3 of `odd/tasks/sohas-dataset.md`): with `--profile <name> --input <raw root> --manifest <manifest.csv>` (all three together, else exit 2; the profile must have `onp_native_labels`), the stage also reads the dataset's own hand-labelled ONP boxes from the label files of the selected frames (the frames index then needs `source_frame`). Each becomes a proposal with `detector=native`, confidence 1.0, the raw class as `query` and the mapped object, after the detector proposals and outside the confidence filter, so it appears drawn in the CVAT review batches. A detector proposal over any native box (IoU >= 0.5) is dropped as a duplicate, whatever object the detector named: the object is already hand-labelled, so the reviewer sees it once, with its native object (`dropped_native_duplicate` in the summary and `meta.counts`); smaller overlaps stay for review. `meta.json` adds `native` (labels map, missing files, dropped boxes) and `inputs.native`; `counts.proposals_by_detector` gains `native`. `run/` passes the three flags automatically when the pipeline's profile has the key. `s06b_detector_recall` ignores `native` proposals.

### `s05r_review/` (stage 5r, review exchange with CVAT)

PROC-01 requires every pre-annotation to be reviewed by hand before training (S5). This stage moves the s05a proposals into CVAT and the reviewed boxes back. The reviewed boxes are not read by `s05_import_labels` yet (T4), and `run/` does not run this stage. Stdlib only: no `ultralytics` / `torch`.

Run:
- `python -m ml.data_cleaning.s05r_review export --proposals <s05a version dir> [--frames-dir ml/datasets/interim/frames] [--output-dir ml/datasets/review/cvat] [--version v1] [--overwrite] [--batch-size 500]`
- `python -m ml.data_cleaning.s05r_review import --batches <export version dir> --cvat-export task_1.zip [--cvat-export task_2.zip ...] [--output-dir ml/datasets/review/onp] [--version v1] [--overwrite]`

`export` rule:
- Every image of `proposals_coco.json` (frames without proposals included) goes to exactly one batch; `video_id` and `split` come from the version's `frames.csv`.
- Frames are sorted by `video_id`, then `frame_id`, and whole videos are packed in that order: a video that does not fit in the open batch starts a new one. A video larger than `--batch-size` fills consecutive full batches and its remainder stays open for the next videos. The plan depends only on the set of frames.
- A frame file missing under `--frames-dir` exits 2 and nothing is written.

`export` outputs in `<output-dir>/<version>/` (one CVAT task per batch):
- `batch_NNN/images/<frame_id>.jpg`: copies of the frames, flat names.
- `batch_NNN/annotations/instances_default.json`: plain COCO 1.0 for CVAT's importer: image ids renumbered per batch, `file_name` = `<frame_id>.jpg`, annotations with `bbox`, `area`, `segmentation: []`, `iscrowd: 0` (no `score` / `detector`), categories = the 14 objects of `common/onp_objects.py` in list order (`celular` = 1).
- `labels.json`: CVAT raw label list (`[{"name": "celular", "attributes": []}, ...]`, list order) to paste in the task constructor.
- `batches.csv`: `batch_id, frame_id, video_id, split, n_proposals`.
- `meta.json`: version, `created_at`, `source` (proposal folder, its `meta.json` path and version), frames dir, batch size and counts (frames, videos, proposals per object, frames per split, per batch).
- `HOW_TO_REVIEW.md`: the CVAT steps (below).

Review in CVAT, per batch: create a task, *Labels* → *Raw* → paste `labels.json`; upload every file of `images/`; *Actions* → *Upload annotations* → COCO 1.0 → `instances_default.json`; review every frame (delete false positives, fix boxes and object type, draw every missed instance of the 14 objects, held or not); mark the job completed; *Actions* → *Export task dataset* → COCO 1.0 (annotations only is enough); run `import`.

`import` rule:
- Each `--cvat-export` is a CVAT COCO 1.0 export `.zip` (every `annotations/instances_*.json` inside is read, nothing is extracted) or a bare `.json`. Images match frames by file-name stem (`<frame_id>`, any folder); categories match the 14 objects by name, whatever their ids.
- A frame is reviewed when its batch is imported. Convention: export a CVAT task only after its job is completed.
- Exit 2, nothing written: an unknown label name, an image not in `batches.csv`, an export covering frames of more than one batch or missing frames of its batch, the same batch passed twice, a bbox that is not four finite numbers or has a non-positive width or height, a bad image size.
- Boxes are clipped to the image; a box with no area left after clipping is dropped and counted (`dropped_outside_image`).

`import` outputs in `<output-dir>/<version>/`:
- `reviewed_boxes.csv`: `frame_id, video_id, split, batch_id, class_name, object, x_min, y_min, width, height, img_width, img_height`; `class_name` is `objeto_no_peligroso`, `object` the subtype; pixels, top-left origin, 2 decimals.
- `review_status.csv`: `frame_id, video_id, split, batch_id, reviewed, n_boxes`, one row per frame of `batches.csv`. Frames of batches not imported have `reviewed=false` and an empty `n_boxes` (not reviewed is not "0 boxes").
- `meta.json`: version, `created_at`, inputs (batches dir and its `meta.json`, exports), imports (batch → export) and counts (frames, reviewed / pending frames, boxes per object, per imported batch, pending batches, dropped outside the image).

Both subcommands: an existing version is not replaced without `--overwrite`; a version is built in a hidden staging folder beside it and moved into place, so a failed run leaves nothing and `--overwrite` leaves no stale batch. `export` never writes inside `--frames-dir`, `import` never inside `--batches`. Exit codes: 0 ok; 2 invalid inputs, unsafe or existing output version.

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `batching.py` (`plan_batches`), `boxes.py` (`clip_box`: validation and clipping), `errors.py` (`ReviewError`). No I/O. |
| `adapters/` | I/O: `cvat_files.py` (COCO documents from a CVAT zip or a JSON file), `output_store.py` (version checks, staged version folders, image copies, CSV / JSON writes). |
| `application/` | Use cases: `export_batches.py` (checks, batches, CVAT COCO documents, labels, `batches.csv` rows, summary, meta, review steps), `import_reviews.py` (export checks, reviewed boxes, review status, summary, meta). |
| `cli.py`, `__main__.py` | Subcommands, argument parsing and exit codes only. |

Tests under `tests/s05r_review/` use tiny synthetic frames (Pillow) and simulated CVAT exports.

### `s05_import_labels/` (stage 5, import half: existing labels)

Reuses the labels a dataset already ships, so only frames without them need hand labelling. It is the import half of stage 5; the other half (5b, pseudo-labels with a model and a tracker) needs a trained model and is not built.

Run: `python -m ml.data_cleaning.s05_import_labels --input <raw dataset root> [--profile uclm] [--manifest ml/datasets/interim/manifest.csv] [--index ml/datasets/interim/frames_index.csv] [--reviewed-onp ml/datasets/review/onp/<version>] [--output-dir ml/datasets/labels] [--version v1] [--overwrite]`

Rule, for every frame with status `kept` in `frames_index.csv`:
- The label file is `<input>/<folder of the manifest rel_path>/<labels.file_name>` (profile `labels` block, `location: beside_video`), read once per video.
- The frame's label image id is `source_frame + labels.frame_id_offset` (UCLM: 1).
- Excluded data (profile `excluded_labels`): every frame of a video whose manifest `source_category` is excluded (label file not read) and every frame with at least one box of an excluded label is `excluded`. It gets its `exclusion_reason`, no box (native or ONP) and is never background; this is not an error.
- Each box's class *name* (never its file-local id) maps through the profile `category_map` and must give `arma_de_fuego`, `cuchillo` or `objeto_no_peligroso`; anything else (e.g. `sin_objeto` or an unknown name) is an error and the box is not written.
- Boxes are scaled to the frame size when `labels.coordinate_space` is `declared_image_size` (factor frame size / size declared for that image in the file; `native` keeps them), clipped to the frame and dropped when their area is below 1 px² after clipping.
- Second source (S6): the reviewed non-dangerous object (ONP) labels of `s05r_review import` (`--reviewed-onp`, the import version folder with `review_status.csv` and `reviewed_boxes.csv`). A frame is ONP-reviewed when its status row says `reviewed == true`. Its ONP boxes are added as `objeto_no_peligroso`, scaled from the CVAT image size to the frame, clipped and dropped like native boxes.
- A frame is background only when its ONP review is confirmed (S7). Without `--reviewed-onp` every frame is `unlabeled`: there is no weapon-only mode (D2). A reviewed frame that is not kept, or whose video or split differs from the index, is an error and the frame is not treated as reviewed.

Label states (`frames.csv` `label_state`):

| State | Meaning |
|---|---|
| `excluded` | Excluded video or frame with a box of an excluded label. No boxes; later stages never use it. |
| `positive` | ONP-reviewed and at least one box (native or ONP). |
| `empty` | ONP-reviewed, no box, video category other than `sin_objeto` (weapon not visible yet): kept as background. |
| `negative` | ONP-reviewed, no box, video category `sin_objeto`: empty labels, valid. |
| `unlabeled` | No confirmed ONP review, or no label file for a weapon video (`arma_de_fuego`, `cuchillo`). Native and reviewed ONP boxes are still written. Reported, not an error here; s07 and s08 block it. |
| `missing_in_labels` | Labelled video, but the frame's image id is not in the file. Error; wins over the ONP review. |

Outputs in `<output-dir>/<version>/` (an existing version is not replaced without `--overwrite`; the version name is letters, digits, `.`, `_`, `-`; nothing is ever written inside `--input`):
- `frames.csv`: `frame_id, video_id, split, category, label_state, box_count, source, exclusion_reason` (`exclusion_reason` is blank unless `excluded`; `source` is `<format>:<file_name>`, e.g. `coco:label.json`, blank without a label file).
- `boxes.csv`: `box_id, frame_id, video_id, split, class_name, x_min, y_min, width, height, img_width, img_height, source_annotation_id, clipped, box_source, original_class`. Pixels in the extracted frame, top-left origin, 2 decimals; `box_id` is `<frame_id>_b<NN>` (native boxes first). `box_source` is `native` or `onp_review`; `original_class` is the raw native class name (e.g. `Handgun`, kept to evaluate per weapon type) or the ONP object key (e.g. `celular`); ONP boxes have a blank `source_annotation_id`.
- `meta.json`: version, profile, `created_at` (UTC ISO), the labels rule used (format, file, offset, coordinate space), input counts (with `onp_review`, the review folder or null, and `onp_reviewed_frames`), label states, class counts, clipped/dropped/scaled counts and boxes `by_source`, `excluded` (profile labels, frames, videos, by reason and by label), per-split counts and the error count.

Summary: frames per label state, excluded frames by reason and label, boxes per class, per split, coordinate space with scaled frames, clipped and dropped boxes, errors (the first 50 are listed on stderr).

Exit codes: 0 ok; 1 label errors (`missing_in_labels`, unmapped box classes; outputs are still written); 2 unreadable or invalid inputs (missing file or column, invalid label file or profile, profile without `labels`, a kept frame whose video is not in the manifest, unsafe or existing output version).

Profile `labels` block (see [profiles/README.md](profiles/README.md)):

```json
{"format": "coco", "file_name": "label.json", "location": "beside_video",
 "frame_id_offset": 1, "coordinate_space": "declared_image_size"}
```

UCLM evidence: `image_id = source_frame + 1` on all 279 label files; each file declares the real video size (640x480 for camera C1, 1920x1080 for C2) and C2 boxes reach x+w 1918.5 / y+h 1078.5, so boxes are in the declared size, which equals the frame size (no scaling happens today; the rule keeps boxes right if frames are ever extracted at another size).

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `labels.py` (`LabelBox`, `LabelImage`, `LabelDocument`, `resolve_class` by name), `geometry.py` (`place_box`: scale, clip, zero-area drop), `errors.py`. No I/O. |
| `ports.py` | `LabelReader` contract (label file → `LabelDocument`, None when absent). |
| `adapters/` | I/O: `coco_reader.py` (COCO file, classes by category name, strict bbox checks), `output_store.py` (version folder checks, atomic `frames.csv` / `boxes.csv` / `meta.json`). |
| `application/import_labels.py` | Use case: kept frames → label states and box rows, summary lines, `meta.json` content. |
| `cli.py`, `__main__.py` | Argument parsing, profile loading and exit codes only. |

Tests mirror the layers under `tests/s05_import_labels/`.

A native box whose raw class is in the profile's `onp_native_labels` (e.g. Sohas: `smartphone` → `celular`, `monedero` → `billetera`, `tarjeta` → `tarjeta`, `billete` → `billete`) is not imported: it is skipped and counted (`skipped_onp_native` in the summary and `meta.boxes`); those objects arrive only through the reviewed ONP source (`--reviewed-onp`), after being preloaded as `s05a_preannotate` proposals.

### `s06_onp_inventory/` (stage 6: reviewed non-dangerous objects and gaps)

Answers "which objects of the list do we already have reviewed, where, and which ones do we still have to record?". It only reads label versions; nothing upstream is changed.

Run: `python -m ml.data_cleaning.s06_onp_inventory --labels uclm=ml/datasets/labels/v2 --labels mock_attack=ml/datasets/mock_attack/labels/v2 [--min-train 30] [--min-val 10] [--min-test 10] [--output-dir ml/datasets/reports/onp_inventory]`

Inputs: one `--labels <name>=<dir>` per dataset (repeatable; without `<name>=` the folder name is the dataset name), each a `s05_import_labels` output with `frames.csv`, `boxes.csv` and `meta.json`. Only boxes with `box_source = onp_review` count: the ones a human confirmed in CVAT. Native weapon boxes are ignored. `excluded` frames do not count as reviewed. Label versions written before the ONP review existed (no `box_source` / `original_class` columns) are rejected with exit 2: import them again with the current stage.

Outputs in `--output-dir`:

| File | Content |
|---|---|
| `inventory.csv` | One row per object x split x dataset, in the order of `common/onp_objects.py`, then train / val / test, then the `--labels` order: `object`, `confused_with`, `detector`, `split`, `dataset`, `instances` (reviewed boxes), `frames` (distinct frames with one), `videos` (distinct videos with one). Every one of the 14 objects appears in every split and dataset, zeros included. |
| `gaps.csv` | One row per object x split whose instances summed over the datasets are below the split minimum: `object`, `split`, `instances`, `minimum`, `missing` (= minimum - instances) and `datasets` (`name=count;name=count`). Same order. Empty when nothing is below the minimum. |
| `meta.json` | `stage`, `created_at`, `minimums`, `inputs` (per dataset: `labels_dir`, labels `version`, frame and box counts) and `totals` (`datasets`, `onp_instances` per split, `onp_instances_by_dataset`, `reviewed_frames` per dataset and split = frames whose `label_state` is not `unlabeled` / `missing_in_labels`, `minimums`, `cells_below_minimum`), `runtime_s`. |

The minimum is a floor per split that flags an object absent or nearly absent in that split, not a training-sufficiency target (Ultralytics' >= 1500 images / >= 10000 instances per class applies to `objeto_no_peligroso` as a whole, measured by `s07_quality`). Defaults: train 30, val 10, test 10 reviewed instances per object. The recording plan gives every object three takes per split, about 30 reviewed instances per object and split from the own recordings alone, so train 30 means "at least one full object block exists" and val / test 10 keep a per-object evaluation possible.

The stdout summary lists the datasets, the ONP instances per split, the number of cells below the minimum out of 42 (14 objects x 3 splits) and one line per gap (`llaves train: 2 of 30 (missing 28)`).

Exit codes: 0 inventory written (gaps are information for the recordings, not a failure); 2 unreadable or invalid inputs (missing file or column, unknown object key, split or box source, duplicated dataset name, negative minimum, malformed `--labels`). Nothing is written on exit 2.

Take check (S12, T9): `--manifest <name>=<file>` (repeatable; `<name>` is a `--labels` dataset): with a manifest from `s00_register --take-objects`, every non-excluded video with an `onp_object` is checked, and those with no reviewed instance of their declared object are listed in the summary (`onp takes checked`, `onp takes without their object`, one line per take) and in `take_check.csv` (`dataset, video_id, take_id, object, reviewed_frames, instances`; `reviewed_frames` 0 = not reviewed yet), plus `take_check` in `meta.json`. Without it the stage behaves as before. A malformed, repeated or unknown `--manifest`, a manifest without `onp_object` or an unknown key exits 2 with nothing written.

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `inventory.py` (counting per cell, gaps, totals, minimum validation), `errors.py`. No I/O. |
| `adapters/io.py` | Labels `meta.json` input, atomic CSV / JSON outputs. |
| `application/build_report.py` | `--labels` parsing, reading one label version, summary lines, meta payload. |
| `cli.py`, `__main__.py` | Argument parsing and exit codes only. |

Tests under `tests/s06_onp_inventory/`.

### `s06b_detector_recall/` (stage 6b: detector recall and SAM 3 fallback list)

Run: `python -m ml.data_cleaning.s06b_detector_recall --proposals ml/datasets/preannotations/v1 --reviewed <s05r_review import version> [--detector yoloe] [--sample-size 50] [--threshold 0.5] [--iou 0.5] [--output-dir ml/datasets/preannotations/recall] [--version v1] [--overwrite]`

Inputs: an `s05a_preannotate` version (`proposals.csv`, `frames.csv`) and the `s05r_review import` version of the same frames (`reviewed_boxes.csv`, `review_status.csv`).

Rules (S4, D4, L32):
- Objects: the catalog objects of `--detector` (`coco` or `yoloe`), in catalog order.
- Sample of an object: the first `--sample-size` frames in `review_status.csv` order that are reviewed, hold at least one reviewed box of the object and are `ok` in the s05a `frames.csv`.
- Instances: the reviewed boxes of the object in its sample. Detected: greedy one-to-one matching (highest IoU first) with proposals of the same frame, object and detector, IoU >= `--iou`. Recall = detected / instances.
- Decision: `insufficient_sample` when the sample is smaller than `--sample-size` (takes precedence), else `sam3_fallback` when recall < `--threshold`, else `ok` (equal is ok).
- A frame whose proposal or reviewed image size differs from the s05a frame size is an error (exit 2), never rescaled.

Outputs in `<output-dir>/<version>/`: `recall.csv` (`object, query, detector, sample_frames, instances, detected, recall, threshold, decision`; recall 4 decimals, empty with no instances) and `meta.json` (inputs, parameters, `created_at`, counts, sample frame ids, `sam3_objects`). Stdout: one line per object and, last, `sam3 objects: ["..."]` (or `none`) ready for the s05a `sam3` entry. Exit codes: 0 written; 2 invalid argument, missing file or column, malformed row, size mismatch, unsafe or existing version without `--overwrite` (nothing written).

Tests under `tests/s06b_detector_recall/`.

### `s07_quality/` (stage 7: quality report and gates)

Measures the dataset before training and stops the pipeline when a blocking gate fails. It only reads; nothing upstream is changed.

Run: `python -m ml.data_cleaning.s07_quality [--manifest ml/datasets/interim/manifest.csv] [--assignment ml/datasets/interim/split_assignment.csv] [--index ml/datasets/interim/frames_index.csv] [--frames-dir ml/datasets/interim/frames] [--labels-dir ml/datasets/labels/v1] [--redundancy ml/datasets/interim/redundancy_index.csv] [--extract-config ml/data_cleaning/s01_extract/config/extract_config.json] [--config ml/data_cleaning/s07_quality/config/quality_gates.json] [--output-dir ml/datasets/reports/<labels version>] [--image-metrics]`

Frames labelled `excluded` are only counted (`counts.excluded`: frames, videos, by reason) and take part in no metric or check; a box left on one is an integrity error. A labels version without the `exclusion_reason` column is rejected (exit 2): import it again.

Inputs: the kept frames of `frames_index.csv` joined with the manifest (`subject_id`, optional `environment`), the split assignment, a labels version (`frames.csv`, `boxes.csv`, `meta.json`) and, optionally, the redundancy index (its `selected` column gives the "selected" counts beside every total). The extract config is read only to know whether the flag thresholds are calibrated (absent: "unknown").

Metrics (`metrics.json`, all numbers; percentages 0..100):

| Block | What |
|---|---|
| `counts` | Frames, videos, boxes, selected frames, frames per label state, excluded frames by reason. |
| `coverage` | Frames, videos and boxes per split for each `category`, `camera_id`, `location_id`, `subject_id`, `environment` (dimensions with no value are skipped). |
| `sufficiency` | Per class: images (frames with >= 1 box) and instances per split, plus the train gap to the targets (Ultralytics guidance: >= 1500 images and >= 10000 instances per class). |
| `background_share` | Per split: frames with label state `empty` or `negative` / frames, vs the target range (default 0-10 %). |
| `boxes` | Relative area (box area / frame area) quantiles and histogram, tiny boxes, and a 10x10 heatmap of box centres per split. Tiny = shortest side under `min_side_px` (32) after letterboxing the frame to `imgsz` (640, the training size; `null` = frame pixels), or area under `max_relative_area` when set. |
| `lighting` | `luma_mean` from the index: distribution overall, per split and per camera, between videos (per-video means) and the mean within-video std. |
| `background_complexity` | Only with `--image-metrics` (reads every frame): edge density = fraction of pixels whose gradient magnitude is above `gradient_threshold` on the frame downscaled to `max_side`, per split and camera. |
| `integrity` | Errors per check with up to 10 example frame ids: `missing_files`, `unreadable_frames`, `frames_without_labels`, `labels_unknown_frames`, `unknown_box_frames`, `out_of_bounds_boxes`, `box_count_mismatch`, `unlabeled_frames`, `missing_in_labels`, `split_mismatch` (index split differs from the assignment). Discarded frames by reason are listed, not counted. `unlabeled` frames are errors here: training on them would teach their weapon as background. With `--redundancy`, only selected frames count as `unlabeled` errors (frames dropped by redundancy never reach the dataset nor the ONP review). |
| `process` | Flags calibrated (yes / no / unknown), redundancy given / redundant count / applied, anonymization: always `NOT DONE: exports contain faces; not for delivery` until stage 3 exists. |
| `annotation_quality` | `not measured yet` (needs stage 4/6). |
| `onp_weapon_overlap` | Pairs of an `objeto_no_peligroso` box and a weapon box (`arma_de_fuego`, `cuchillo`) of the same frame with IoU >= `iou_threshold` (default 0.5, inclusive), counted over selected labelled frames: total pairs, frames, pairs per split, ONP / weapon box counts and up to 10 examples (frame id, split, ONP object from `original_class`, weapon class, IoU). Such a pair means the same object was labelled as weapon and as non-dangerous: fix it in review. Without ONP boxes it is `applicable: false` (not applicable, never an error). |
| `gates`, `gate_summary` | Result of every gate and their counts. |

`quality_report.html` shows the same numbers: a gate summary card at the top (BLOCKED / READY WITH WARNINGS / READY), then the sections with tables and inline SVG charts (hover a bar or cell for its value). It is self-contained (inline CSS and SVG, no script, no external URL), follows the system light/dark theme and fits a phone screen.

Gates (`s07_quality/config/quality_gates.json`, committed: the team's thresholds). Each gate is `{"id", "description", "severity": "blocking" | "warning", ...threshold}`; a gate left out of the list is not evaluated.

| Gate | Default severity | Rule |
|---|---|---|
| `integrity` | blocking | integrity errors <= `max_errors` (0) |
| `class_in_every_split` | blocking | every class with boxes has boxes in train, val and test |
| `no_empty_split` | blocking | every split holds frames |
| `background_share` | warning | every split inside the `background_share` range |
| `sufficiency` | warning | no train gap for any class |
| `tiny_boxes` | warning | tiny boxes <= `max_pct` (20 %) |
| `flags_calibrated` | warning | at least one extract flag threshold is not null |
| `anonymization` | warning | faces anonymized (always fails today) |
| `onp_weapon_overlap` | warning | no ONP / weapon pair at or above the IoU threshold (passes as not applicable without ONP boxes) |

The other sections of the config are `sufficiency` (`min_images_per_class`, `min_instances_per_class`), `background_share` (`min_pct`, `max_pct`), `tiny_box` (`min_side_px`, `imgsz`, `max_relative_area`), `edge_density` (`gradient_threshold` 40.0 on 0..255 gray, `max_side` 320) and `onp_overlap` (`iou_threshold` 0.5, a number in (0, 1]). Validation is strict: unknown keys or gate ids, a gate listed twice, an unknown severity, an empty description, booleans as numbers or out-of-range values exit 2.

Exit codes: 0 no blocking gate failed (warnings allowed); 1 a blocking gate failed (both outputs are still written); 2 unreadable or invalid inputs (missing file or column, bad JSON, invalid config, frames dir not a directory).

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `records.py` (`FrameRecord`, `BoxRecord`), `metrics.py` (coverage, sufficiency, background share, box geometry, lighting, integrity checks, distributions), `config.py` (`QualityConfig`, `GateSpec`, validation), `gates.py` (gate rules, pass / warn / fail, summary), `errors.py`. No I/O. |
| `ports.py` | `EdgeMeter` contract (frame image → edge density). |
| `adapters/` | I/O: `json_io.py` (config, extract flags, labels meta, atomic outputs), `image_metrics.py` (Pillow edge density), `html_report.py` (self-contained page with inline SVG). |
| `application/build_quality.py` | Use case: join inputs → integrity checks → metrics → gates, summary lines. |
| `cli.py`, `__main__.py` | Argument parsing and exit codes only. |

Tests mirror the layers under `tests/s07_quality/`.

### `s08_materialize/` (stage 8: train / val / test with leakage checks)

Builds the training tree from the frozen split assignment and checks leakage between splits. It only reports: frames are never moved between splits. Fix a blocking failure upstream by reassigning whole groups in `s00_split`, never single frames.

Run: `python -m ml.data_cleaning.s08_materialize [--index ml/datasets/interim/frames_index.csv] [--frames-dir ml/datasets/interim/frames] [--labels-dir ml/datasets/labels/v1] [--redundancy ml/datasets/interim/redundancy_index.csv] [--manifest ...] [--assignment ...] [--config ml/data_cleaning/s08_materialize/config/materialize_config.json] [--output ml/datasets/processed/<name>] [--name dataset] [--link hardlink|copy] [--overwrite] [--check-only] [--report PATH]`

Frames labelled `excluded` are never materialized (no image, no empty label file); the summary and `leakage_report.json` (`selection.excluded`) count them by reason. A labels version without the `exclusion_reason` column is rejected (exit 2): import it again.

Selection: frames with index `status == kept`; with `--redundancy`, only rows with `selected == true` (a kept frame missing from the redundancy index is an error). Every selected frame must be ready to train on: label state `positive`, `empty` or `negative`, box count consistent with the state, detection classes only, split equal to the assignment. Any other case (`unlabeled`, `missing_in_labels`, absent from the labels, `invalid_label_state`, `box_count_mismatch`, `unknown_class`, `split_mismatch`, `not_in_assignment`) is blocking: the frames are listed by reason and nothing is written.

Output (Ultralytics layout):

```text
<output>/
├── images/{train,val,test}/<frame_id>.jpg   hardlinks to the frames (copies with --link copy or across filesystems)
├── labels/{train,val,test}/<frame_id>.txt   one "class cx cy w h" line per box, normalized to [0, 1], 6 decimals; empty file = no object
├── materialized_index.csv                   frame_id, video_id, split, label_state, box_count, n_<class>, image/label rel path, sha256, phash
├── leakage_report.json                      selection, per-split counts, checks, link counts, runtime
└── .materialize_dataset                     marker: --overwrite only replaces a folder holding it
```

Class ids come from `common/categories.py` `DETECTION_CLASSES` (single source of truth, PROC-01): 0 `arma_de_fuego`, 1 `cuchillo`, 2 `objeto_no_peligroso`; `sin_objeto` frames get an empty label file. Hardlinks share the frame's inode, so never edit an output image in place. The output is never written inside the frames dir.

Leakage checks (`config/materialize_config.json`):

| Check | Status on failure | Rule |
|---|---|---|
| `group:<key>` for `blocking_group_keys` (`video_id`, `location_id`) | fail | each value in one split (`video_id` must always block) |
| `group:<key>` for `warning_group_keys` (`subject_id`, `camera_id`) | warn | same rule; UCLM has subject `V1` and camera `C1` in every split, so these warn |
| `identical_files` | fail | no image sha256 in two splits |
| `near_duplicates` | warn | cross-split pairs with pHash Hamming <= `near_duplicate_max_hamming` (4), counted per split pair; `near_duplicate_sample` (50) pairs listed, drawn with `seed` (42). pHash is the stage-2 function; distances use numpy XOR + popcount in chunks |
| `class_coverage` | fail | every detection class with boxes anywhere has boxes in every split |

`--check-only` runs selection and checks without writing the tree (use it before materializing); `--report PATH` saves the JSON report in either mode. Exit codes: 0 no blocking failure (warnings allowed); 1 a frame not ready or a blocking check failed (nothing materialized); 2 unreadable inputs, invalid config or unsafe output (non-empty without `--overwrite`, no marker, inside or around the frames dir).

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `selection.py` (`select_frames`, `SelectedFrame`, `Box`), `yolo.py` (YOLO lines, label text), `leakage.py` (group, identical-file, near-duplicate and class-coverage checks, per-split counts), `config.py` (`MaterializeConfig`, validation), `errors.py`. No I/O. |
| `adapters/` | I/O: `fingerprint.py` (sha256 + stage-2 pHash), `output_tree.py` (marker-guarded output, hardlink/copy placement), `json_io.py` (config in, report out). |
| `application/materialize.py` | Use case: select → fingerprint → check → write tree and index, report and summary lines. |
| `cli.py`, `__main__.py` | Argument parsing and exit codes only. |

Tests mirror the layers under `tests/s08_materialize/`.

### `s08b_merge/` (stage 8b: merge several s08 datasets)

Combines finished `s08_materialize` outputs into one dataset after each source has its own curation (own `data_root`, split, redundancy and labels). Frames keep their split; nothing is re-selected or re-hashed (fingerprints come from the input indexes). Inputs are never modified. `run/` does not run it: it needs several pipelines' outputs.

Run: `python -m ml.data_cleaning.s08b_merge --source uclm=ml/datasets/processed/uclm_v1 --source mock_attack=ml/datasets/mock_attack/processed/mock_attack_v1 [--source sohas=ml/datasets/sohas/processed/sohas_v1] [--name merged_v1] [--output ml/datasets/processed/<name>] [--config ml/data_cleaning/s08_materialize/config/materialize_config.json] [--link hardlink|copy] [--overwrite] [--check-only]`, then `python -m ml.data_cleaning.s10_export --dataset ml/datasets/processed/merged_v1 --card-config ml/data_cleaning/s10_export/config/merged_card.json --quality-dir uclm=ml/datasets/reports/v1 --quality-dir mock_attack=ml/datasets/mock_attack/reports/v1` (the card then documents each source: see `s10_export/`).

Each `--source NAME=PATH` (at least two, names `[A-Za-z0-9_-]+`, distinct folders) must hold the `.materialize_dataset` marker, a `leakage_report.json` without blocking failures (warnings are allowed and carried: the merged status is the worst of the inputs and the combined checks), a `materialized_index.csv` whose files exist, and `DETECTION_CLASSES` as its classes (and as its `data.yaml` names when present). No `frame_id`, image or label path may be in two inputs. Any violation is listed and nothing is written (exit 1).

Combined leakage reuses the s08 checks on the union with the s08 config's near-duplicate settings: `group:video_id` and `identical_files` (fail), cross-split `near_duplicates` (warn) and `class_coverage` (fail). The index has no other group column, so location / subject / camera stay checked per input; their results are kept under `datasets.<name>.checks` in the report.

Output: `images/` and `labels/` per split as hardlinks to the input files (copies with `--link copy` or across filesystems, the s08 rule), `materialized_index.csv` (the s08 columns after a first `dataset` column), `leakage_report.json` (status, combined checks and counts, per-dataset path / status / counts / checks, link counts) and the s08 marker `.materialize_dataset` (needed by `s10_export`; its text names `s08b_merge`, and `--overwrite` only replaces a folder whose marker does). Exit codes: 0 merged; 1 inputs not mergeable or a blocking check failed; 2 bad arguments, unreadable inputs, invalid config or unsafe output (non-empty without `--overwrite`, not ours, inside or around an input).

| Path | Layer / responsibility |
|---|---|
| `domain/merge.py` | Pure rules: `--source` spec, `data.yaml` names, per-input preconditions, class and collision checks, merged rows and frames for the s08 checks. |
| `adapters/` | `inputs.py` (read an s08 folder), `output_tree.py` (marker-guarded output). Placement reuses `s08_materialize.adapters.output_tree.place_image`. |
| `application/merge.py` | Use case: preconditions → s08 `run_checks` on the union → write tree and index, report and summary lines. |
| `cli.py`, `__main__.py` | Argument parsing and exit codes only. |

Tests under `tests/s08b_merge/`.

### `s10_export/` (stage 10: export, version, document)

Turns a `s08_materialize` output into a versioned, documented dataset ready to train on. It writes only the four files it owns, next to the tree; images and labels are never touched.

Run: `python -m ml.data_cleaning.s10_export --dataset ml/datasets/processed/<name> [--card-config ml/data_cleaning/s10_export/config/uclm_card.json] [--quality-dir <folder with metrics.json>] [--labels-dir ml/datasets/labels/v1] [--manifest ml/datasets/interim/manifest.csv] [--version v1] [--check-only]`

Preconditions (exit 1, nothing written): the folder holds the `.materialize_dataset` marker and a `leakage_report.json` without a failed check.

ONP provenance (S10): with `--labels-dir`, the labels `meta.json` `inputs.onp_review` is followed to the `s05r_review import` meta, its `inputs.batches_meta` (the export meta) and that one's `source.meta` (the `s05a_preannotate` meta). The processing table then gets `s05a_preannotate` (version, confidence, imgsz; per detector: weights, weights sha256, ultralytics version, prompts, class filter) and `s05r_review` (batch size, batches, reviewed and pending frames, boxes) rows before `s05_import_labels`, whose row adds the ONP reviewed frames and boxes by source; their `meta.json` files are listed in `export_meta.json` `configs`, and the reproduce section gains the s05a, `s05r_review export` and `s05r_review import` commands (the CVAT zips are a placeholder). Labels without an ONP review (`onp_review` null or absent) get a `NO ONP REVIEW` warning in the card and on stderr. A broken chain (a referenced meta missing, unreadable or not a JSON object) exits 2 and writes nothing; recorded paths are absolute, so moving the datasets folder breaks it.

Merged datasets: when `leakage_report.json` has `"mode": "merge"` (an `s08b_merge` output; the index then needs its `dataset` column), the card's summary lists each source with its profile (from the labels `meta.json` its own leakage report points to, else its `export_meta.json`) and image count; counts add a table per dataset x split; capture points to each source's card; processing is one `s08b_merge` row (sources, link counts, status) plus the card row; leakage adds each source's status and checks; reproduce runs `run --pipeline <name>` per source, `s08b_merge` with the recorded sources and config, then `s10_export`; the version history names the merge. `--quality-dir NAME=DIR` (repeat once per source; names must be merge sources, a missing one is stated in the card) gives one gate table per source; a single plain `--quality-dir DIR` keeps one table; mixing both forms, two plain dirs, or `NAME=DIR` on a non-merged dataset exits 2. `export_meta.json` gains `datasets.<name>` (path, profile, card, frames, images, status, counts, quality). Without the merge mode nothing changes.

Validation (exit 1 with the list, nothing written): every image has a label file and every label file an image; label lines are `class cx cy w h` with an integer class id in `0..2` and four numbers in [0, 1] (an empty file means no object); no split is empty; a class with boxes in one split has boxes in all of them; every image header opens with Pillow (no full decode); `materialized_index.csv` lists exactly the images on disk.

Output, added to the dataset folder (re-running replaces only these):

```text
<dataset>/
├── data.yaml          train/val/test folders, nc 3, names 0 arma_de_fuego, 1 cuchillo, 2 objeto_no_peligroso
├── DATASET_CARD.md    summary, sources & license, consent, classes, counts per split x label state x class,
│                      capture conditions (--manifest), processing (stage config hashes, key parameters),
│                      quality gates (--quality-dir), leakage checks, limitations, uses, how to reproduce
├── checksums.sha256   sha256 of every image and label, sorted, relative paths: `sha256sum -c checksums.sha256`
└── export_meta.json   version, created_at (UTC), git commit, profile (from --labels-dir meta.json),
                       config paths + sha256 per stage, counts, quality gate summary, leakage status
```

`data.yaml` has no `path` key on purpose: Ultralytics resolves a relative `path` that exists against the working directory (so `path: .` would only work when training from the dataset folder), while without it the root is the folder holding `data.yaml`. The dataset can be moved and trained from anywhere.

The card config (`config/<name>_card.json`) holds the fields only people can fill: `title`, `version`, `sources` (list of `name`, `url_or_reference`, `license`, `notes`), `consent` (text or `null`), `intended_use`, `out_of_scope_use`, `authors`, `contact`, `anonymized` (bool), `known_limitations` (list). Validation is strict (unknown or missing keys, wrong types: exit 2). License and consent are stated only here, never tracked per video. Every text containing `TODO` prints a warning and is listed at the top of the card. Shipped: `uclm_card.json` (CC BY-NC 3.0, Mendeley Data; `authors`/`contact` still `TODO`) and `own_recordings_card.json` (template: license, consent and limitations are `TODO`).

Anonymization (stage 3) is not built: unless the card config says `anonymized: true`, the card opens with a NOT ANONYMIZED warning and the run prints it. Such a dataset is for internal experiments only, not for delivery.

Train with the exported dataset (Ultralytics):

```sh
yolo detect train data=ml/datasets/processed/<name>/data.yaml model=yolo26n.pt imgsz=640
```

or `YOLO("yolo26n.pt").train(data="ml/datasets/processed/<name>/data.yaml", ...)`. `ml/scripts/train.py` uses `data="../datasets/data.yaml"`, resolved against the working directory: point that argument at the exported `data.yaml` (or copy the file there and keep its `train`/`val`/`test` entries relative to the dataset folder).

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `data_yaml.py` (`render_data_yaml`), `checksums.py` (`render_checksums`), `validation.py` (`parse_label`, `validate_dataset`), `card_config.py` (`CardConfig`, `todo_fields`), `summary.py` (counts from the index, capture conditions from the manifest), `card.py` (`render_card`). No I/O. |
| `adapters/` | I/O: `tree_scan.py` (split listing, Pillow header check), `files.py` (sha256, JSON in, atomic text out), `git_info.py` (`git rev-parse HEAD`, None without git). |
| `application/export.py` | Use case: preconditions, processing record, `export_meta.json`, rendered files. |
| `cli.py`, `__main__.py` | Argument parsing, warnings and exit codes (0 exported or valid; 1 precondition or validation failed; 2 unreadable inputs or invalid card config). |

Tests mirror the layers under `tests/s10_export/`.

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
