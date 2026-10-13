# Data cleaning

Everything used to prepare and clean the dataset lives here. Training code stays in `ml/scripts/`.

Run everything from the repository root. Datasets and reports live under `ml/datasets/` (git-ignored).

## Pipeline stages

| Module | Purpose |
|---|---|
| `s00_register.py` | Build `manifest.csv` from videos (ffprobe, sha256, camera/location/subject, license). |

Run: `python -m ml.data_cleaning.s00_register --input <videos root> --output <manifest.csv>`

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
