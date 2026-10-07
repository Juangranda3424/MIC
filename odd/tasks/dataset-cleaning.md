# Dataset cleaning (MIC)

## Goal
Clean as much data as possible LOCALLY before the next honest training run. Training runs only in Colab (`notebooks/train_colab.ipynb`); locally we keep data preparation, split, and validation.

## Scope
- Dataset: `ml/datasets/processed/weapons_yolo`
- Read class names from `data.yaml` (single source of truth), never hardcoded.
- Audit and fix labels/images before any retraining.
- Split by video must stay leak-free.

## Tasks

- [x] Step 1 — Unify classes: `ml/scripts/validate_dataset.py` reads `names` from `data.yaml` (map or list) instead of a hardcoded `CLASS_NAMES` of Rifle/Handgun. Commit `01d63da`. Verified: real dataset reports `{'weapon': 3127}`, rejects out-of-range class, list format OK.
- [x] Step 2 — Audit 18 tiny boxes (area < 0.001 of image) via contact sheet: real weapon at distance or annotation error? Decide keep/delete per label.
  - Evidence: `ml/scripts/audit_tiny_boxes.py` (new) generates contact sheets + CSV manifest. Output: `ml/datasets/processed/reports/tiny_boxes/` (gitignored via `ml/.gitignore`). Reproduces the 18 boxes exactly (train 15 / val 2 / test 1).
  - Audit result: 15 boxes sit on a hand-held weapon at the person's hand/hip — kept. 3 were off-target and deleted on user approval: `val/PCW7_C2_P5_V3_HB_2_00018`, `val/PCW7_C2_P5_V3_HB_2_00019` (box on a printed photo of the wall banner) and `train/PCH5_C2_P3_V1_HB_1_00016` (box on empty wall left of the running person's head).
  - Verification: `validate_dataset.py` → `7298 imágenes, 3124 objetos, 4174 negativas` (3127→3124 objects, 4171→4174 negatives). `audit_tiny_boxes.py` now reports 15 (train 14 / val 0 / test 1).
- [ ] Step 3 — Audit 4171 negatives (56%): contact sheets of empty labels to confirm no hidden weapon (a negative containing a weapon teaches the model to ignore weapons).
- [ ] Step 4 — Blurry/dark detection: Laplacian variance + brightness; delete useless ones or mark them as candidates for the AI improvement module of plus INV-02.
  - Evidence: `ml/scripts/audit_blurry.py` (new) scores every image (Laplacian variance + mean brightness) and writes `quality_all.csv`, `flagged.csv` and contact sheets under `ml/datasets/processed/reports/blurry/` (gitignored).
  - Run (2026-10-07): 7298 images. Sharpness min 24.9 / p10 60.7 / median 140.4 / max 668.5. Brightness min 80.5 / median 99.6 / max 143.7 — **no dark or overexposed outliers at all** (absolute thresholds 40/245 never fired).
  - Flagged at `--max-sharpness 60`: 646 (8.9%), train 457 / val 109 / test 80 — 187 with objects, 459 negatives.
  - Threshold ladder (for the human pass): `<30` 13 imgs, `<40` 77 (all negatives), `<50` 112 (all negatives), `<60` 646, `<75` 1565.
  - Key insight: **every image under sharpness 50 is a negative** — blur only co-occurs with annotated weapons in the 50–60 band (187 images, train 141 / val 19 / test 27, from 43 distinct source videos). Assumption (not yet verified by eye): a blurriest-of-all negative is low risk because a weapon nobody can see is a weapon nobody can learn from — still needs a spot check before deprioritising that group.
  - Final review set generated with `--max-sharpness 60 --only-with-objects` → 187 images → `flagged_01..12.png` in `ml/datasets/processed/reports/blurry/`. The script now deletes stale `flagged_*.png` before writing.
  - Review UI: `ml/scripts/build_review_gallery.py` builds `reports/blurry/review.html` (self-contained, opens via `file://`). Grid + lightbox, keyboard `←/→` navigate, `K` keep / `D` delete / `U` undo, localStorage persistence, `Exportar CSV` writes `review_decisions.csv`. Verified: 187 embedded entries, 0 broken relative paths, `node --check` passes on the extracted script, all `getElementById` targets exist.
  - Human decision pending.
- [ ] Step 5 — Perceptual-hash dedup (optional): remove near-identical frames within the same split.
- [ ] Step 6 — Final validation (`validate_dataset.py` + split overlap check) + commit + push → user trains in Colab.

## Dataset state (verified 2026-10-06)
- `ml/datasets/processed/weapons_yolo`: 7298 imgs (train 5101 / val 1097 / test 1100), 3127 objects, 4171 negatives, single class `weapon`, 867M.
- 18 boxes with area < 0.001 (train 15, val 2, test 1); median weapon area 0.0068 (very small objects, typical CCTV).
- Video-grouped split already applied, no leakage (commit `544e431`).

## Commits on main (not pushed yet)
- `544e431` fix(ml): split dataset by video to prevent train/test leakage
- `01d63da` fix(ml): read class names from data.yaml in validate_dataset

## Route declaration
- Step 1: delegated/direct as executed in prior session; commit evidence recorded above.
- Step 2+: decide per task; delegation triggers apply when 4+ files are needed to understand the work or 2+ non-trivial files are written.

## Next step
Step 3: contact sheets of the 4174 negatives (56%) to confirm no hidden weapon.
