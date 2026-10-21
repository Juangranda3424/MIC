# Legacy scripts

Standalone scripts written for the old `weapons_yolo` YOLO dataset (images and labels already split). They are kept for reference and reuse (for example, the near-duplicate logic of `audit_duplicates.py`), but they are **not part of the curation pipeline** and no stage imports them.

Each script resolves the repository root from its own location, so run them from the repository root as `python ml/data_cleaning/legacy/<script>.py --help`.

| Script | Purpose |
|---|---|
| `audit_blurry.py` | Blur/brightness scores and contact sheets. |
| `audit_tiny_boxes.py` | Very small boxes. |
| `audit_duplicates.py` | Near-duplicates (pHash, then pixel MSE). |
| `audit_negatives.py` | Model-free triage of negatives by clip timeline. |
| `build_review_gallery.py` | HTML gallery to mark keep/delete and export decisions. |
| `split_yolo_dataset.py` | Split grouped by source video. |
| `validate_dataset.py` | Integrity check of the YOLO dataset. |
