# Data cleaning

Everything used to prepare and clean the dataset lives here. Training code stays in `ml/scripts/`.

Run everything from the repository root. Datasets and reports live under `ml/datasets/` (git-ignored).

## Pipeline stages

| Module | Purpose |
|---|---|
| `register/` (stage 0) | Build `manifest.csv` from videos (ffprobe fps/resolution/duration/codec, sha256, camera/location/subject, unified `category` plus raw `source_category`, `license_or_consent`) with per-video `status` (accepted/pending_label/excluded) and `exclusion_reason`. |

Run: `python -m ml.data_cleaning.register --input <videos root> --output <manifest.csv> --license "CC BY-NC 3.0"`
(`--license` and `--environment` apply to every row of the run; a blank license excludes the row with `missing_license`.)
(`python -m ml.data_cleaning.s00_register ...` is a compatibility shim with identical behavior.)

### `register/` layout

| Path | Layer / responsibility |
|---|---|
| `domain/` | Pure rules: `categories.py` (unified categories `arma_de_fuego`/`cuchillo`/`objeto_no_peligroso`/`sin_objeto`, source-label and name-code mapping), `naming.py` (name regex), `criteria.py` (thresholds, `evaluate_row`), `video_record.py` (`VideoRecord`, `COLUMNS`). No I/O. |
| `ports.py` | `VideoProbe` / `ProbeResult` contracts. |
| `adapters/` | I/O: `ffprobe_probe.py`, `filesystem.py` (scan, sha256, label.json), `csv_manifest.py`. |
| `application/build_manifest.py` | Use case: scan → probe → dedup → status, plus summary lines. |
| `cli.py`, `__main__.py` | Argument parsing and exit codes only. |

Tests mirror the layers under `tests/register/`.

### `split/` (stage 0: partition and test freeze)

Assigns every assignable video (`accepted` or `pending_label`) to train/val/test by group, before any labeling. `excluded` rows are skipped.

Run: `python -m ml.data_cleaning.split [--manifest ml/datasets/interim/manifest.csv] [--config ml/data_cleaning/split/config/split_groups.json] [--output ml/datasets/interim/split_assignment.csv] [--freeze | --unfreeze]`

Output columns: `video_id, sha256, category, location_id, subject_id, camera_id, split`.

Config (`split/config/split_groups.json`, committed: it is the freeze record):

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

Tests mirror the layers under `tests/split/`.

## Audits and tools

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
