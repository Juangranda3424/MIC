# Dataset cleaning (MIC)

## Goal
Clean as much data as possible LOCALLY before the next honest training run. Training runs only in Colab (`notebooks/train_colab.ipynb`); locally we keep data preparation, split, and validation.

## Scope
- Dataset: `ml/datasets/processed/weapons_yolo`
- Read class names from `data.yaml` (single source of truth), never hardcoded.
- Audit and fix labels/images before any retraining.
- Split by video must stay leak-free.

## Tasks

- [x] Step 1 — Unify classes: `ml/data_cleaning/validate_dataset.py` reads `names` from `data.yaml` (map or list) instead of a hardcoded `CLASS_NAMES` of Rifle/Handgun. Commit `01d63da`. Verified: real dataset reports `{'weapon': 3127}`, rejects out-of-range class, list format OK.
- [x] Step 2 — Audit 18 tiny boxes (area < 0.001 of image) via contact sheet: real weapon at distance or annotation error? Decide keep/delete per label.
  - Evidence: `ml/data_cleaning/audit_tiny_boxes.py` (new) generates contact sheets + CSV manifest. Output: `ml/datasets/processed/reports/tiny_boxes/` (gitignored via `ml/.gitignore`). Reproduces the 18 boxes exactly (train 15 / val 2 / test 1).
  - Audit result: 15 boxes sit on a hand-held weapon at the person's hand/hip — kept. 3 were off-target and deleted on user approval: `val/PCW7_C2_P5_V3_HB_2_00018`, `val/PCW7_C2_P5_V3_HB_2_00019` (box on a printed photo of the wall banner) and `train/PCH5_C2_P3_V1_HB_1_00016` (box on empty wall left of the running person's head).
  - Verification: `validate_dataset.py` → `7298 imágenes, 3124 objetos, 4174 negativas` (3127→3124 objects, 4171→4174 negatives). `audit_tiny_boxes.py` now reports 15 (train 14 / val 0 / test 1).
- [ ] Step 3 — Triage of the 4174 negatives. Tooling DONE (2026-10-08), human pass pending.
  - Evidence: `ml/data_cleaning/audit_negatives.py` (new). Model-free triage ordered by suspicion using the clip's own frame timeline (no torch/ultralytics locally; division of labor keeps heavy inference in Colab):
    - `rodeado` (51): negative with a weapon-annotated frame BEFORE and AFTER in the same clip — highest suspicion, reviewable by eye. CSV `tier_rodeado.csv` + 4 contact sheets.
    - `adyacente` (1077): within 2 frames of an annotated weapon.
    - `lejano` (925): in a clip that has weapons, but far from them.
    - `vacio` (2121): clips with no weapon at all (empty scene) — low risk, spot-check only.
  - Rationale: 2053 of 4174 negatives (49%) live in clips that DO contain weapons; median distance from a mixed-clip negative to the nearest annotated frame is 2.
  - Caveat: the 51 sheets show people walking, but at contact-sheet scale it is NOT possible to confirm whether a weapon is held. Human decision pending, same criteria as Step 4 (can the weapon be distinguished?).
  - Decision taken (user, 2026-10-08): keep the video-grouped split; the 5 physical scenes appearing in train/val/test is accepted because deployment is on these same fixed cameras. Eval measures "same scene, new moment".
- [ ] Step 4 — Blurry/dark detection: Laplacian variance + brightness; delete useless ones or mark them as candidates for the AI improvement module of plus INV-02.
  - Evidence: `ml/data_cleaning/audit_blurry.py` (new) scores every image (Laplacian variance + mean brightness) and writes `quality_all.csv`, `flagged.csv` and contact sheets under `ml/datasets/processed/reports/blurry/` (gitignored).
  - Run (2026-10-07): 7298 images. Sharpness min 24.9 / p10 60.7 / median 140.4 / max 668.5. Brightness min 80.5 / median 99.6 / max 143.7 — **no dark or overexposed outliers at all** (absolute thresholds 40/245 never fired).
  - Flagged at `--max-sharpness 60`: 646 (8.9%), train 457 / val 109 / test 80 — 187 with objects, 459 negatives.
  - Threshold ladder (for the human pass): `<30` 13 imgs, `<40` 77 (all negatives), `<50` 112 (all negatives), `<60` 646, `<75` 1565.
  - Key insight: **every image under sharpness 50 is a negative** — blur only co-occurs with annotated weapons in the 50–60 band (187 images, train 141 / val 19 / test 27, from 43 distinct source videos). Assumption (not yet verified by eye): a blurriest-of-all negative is low risk because a weapon nobody can see is a weapon nobody can learn from — still needs a spot check before deprioritising that group.
  - Final review set generated with `--max-sharpness 60 --only-with-objects` → 187 images → `flagged_01..12.png` in `ml/datasets/processed/reports/blurry/`. The script now deletes stale `flagged_*.png` before writing.
  - Review UI: `ml/data_cleaning/build_review_gallery.py` builds `reports/blurry/review.html` (self-contained, opens via `file://`). Grid + lightbox, keyboard `←/→` navigate, `K` keep / `D` delete / `U` undo, localStorage persistence, `Exportar CSV` writes `review_decisions.csv`. Verified: 187 embedded entries, 0 broken relative paths, `node --check` passes on the extracted script, all `getElementById` targets exist.
  - Human review DONE (2026-10-08): user reviewed all 187 in `review.html` and exported `ml/datasets/processed/reports/blurry/review_decisions.csv` → **173 keep / 14 del**.
  - Deletions applied 2026-10-08: the 14 images + 14 label files were removed from `weapons_yolo` after copying both to `ml/datasets/processed/reports/blurry/deleted/{train,val,test}/` (28 files, the dataset is gitignored so this backup is the only copy). All 14 had `objects=1` (sharpness 55.5–59.6).
  - Deleted: `train/PCW1_C1_P2_V1_HB_3_00008`, `train/PAW1_C1_P2_V1_HB_4_00014`, `train/PCW9_C1_P2_V1_HB_8_00020`, `val/PAW8_C1_P2_V1_HB_8_00007`, `train/PAW6_C1_P2_V1_HB_4_00017`, `train/PCW1_C1_P2_V1_HB_3_00007`, `train/PAW8_C1_P2_V1_HB_2_00005`, `test/PAW5_C1_P2_V1_HB_4_00015`, `train/PAW8_C1_P2_V1_HB_2_00017`, `train/PAW1_C1_P2_V1_HB_4_00005`, `train/PAW6_C1_P2_V1_HB_4_00014`, `train/PCW9_C1_P2_V1_HB_8_00006`, `train/PAW1_C1_P2_V1_HB_4_00006`, `val/PAW8_C1_P2_V1_HB_8_00018`.
  - Verification: `validate_dataset.py` → `7284 imágenes, 3110 objetos, 4174 negativas`; 0 orphan labels (7298→7284 imgs, 3124→3110 objects, negatives unchanged at 4174 as expected — all deleted rows were positives).
  - Step 4 COMPLETE.
- [x] Step 5 — Perceptual-hash dedup (2026-10-08): audited, **nothing to delete**.
  - Evidence: `ml/data_cleaning/audit_duplicates.py` (new). Two-stage test: pHash 64-bit as cheap candidate filter (1,732,364 candidate pairs at distance <= 4), then real pixel MSE on 128x128 grayscale (117,666 confirmed at MSE <= 25). Output: `reports/duplicates/duplicate_pairs.csv`, `duplicate_groups.csv`, 12 contact sheets (gitignored).
  - Why two stages: pHash alone reported 1,732,364 pairs including 762,335 "cross-split" — a false alarm. Fixed CCTV cameras make different scenes collide on low-frequency structure; measured MSE at 512px for hash-identical pairs ranged 3.9 to 159. Pipeline verified against random hashes (odd distances present) and DCT verified orthogonal (1e-15 vs reference DCT-II).
  - Findings (7,284 imgs, 398 clip files, 5 physical scenes: C1_P1, C1_P2, C1_P4, C2_P3, C2_P5):
    - **0 byte-identical files.**
    - **0 cross-scene near-duplicates**: every confirmed pair belongs to the same physical scene. No duplicated footage between scenes.
    - **0 same-video pairs cross splits** — confirms the video-grouped split (544e431) is intact.
    - 117,666 confirmed pairs: misma_escena 105,421 (53,536 cross-split), misma_sesion 6,567 (2,882 cross-split), mismo_video 5,678.
    - **Scene overlap across splits**: all 5 physical scenes appear in train, val and test (inherent to split-by-video with fixed cameras). Eval therefore measures "same scene, new moment", not generalization to unseen scenes.
    - Cross-split pairs with a weapon annotated in BOTH images: 77, none with MSE <= 5 (lowest 5.59) — i.e. different moments, not leaked moments.
    - Temporal redundancy: 5,678 near-identical same-video pairs; optional subsampling, no correctness impact.
  - Conclusion: no deletions recommended. Decision on scene-level split left to the user (see decision below).
- [ ] Step 6 — Final validation (`validate_dataset.py` + split overlap check) + commit + push → user trains in Colab.

## Dataset state (verified 2026-10-08)
- `ml/datasets/processed/weapons_yolo`: 7284 imgs (train 5090 / val 1095 / test 1099), 3110 objects, 4174 negatives, single class `weapon`, 867M.
- 15 tiny boxes remain (all on a real hand-held weapon, kept).
- Video-grouped split already applied, no video-level leakage (commit `544e431`, re-confirmed by Step 5).
- Only 5 physical scenes (C1_P1, C1_P2, C1_P4, C2_P3, C2_P5), all present in train, val and test.

## Commits on main (not pushed yet)
- `544e431` fix(ml): split dataset by video to prevent train/test leakage
- `01d63da` fix(ml): read class names from data.yaml in validate_dataset
- `3773456` feat(ml): add tiny-box audit script and dataset-cleaning record
- `5cb11e7` feat(ml): add blurry/dark image quality audit script
- `2eaa5f9` feat(ml): filter blurry sheets to labelled images and clear stale sheets
- `e1a7acc` feat(ml): add HTML review gallery generator for image triage

## Route declaration
- Step 1: delegated/direct as executed in prior session; commit evidence recorded above.
- Step 2: direct (3 files touched, mechanical deletion with user approval).
- Step 4 deletion application: direct inline — single CSV-driven loop, no research, no unresolved design decision. Delegation triggers did not fire (1 file read + mechanical operation).
- Step 5: direct inline — one new script (`ml/data_cleaning/audit_duplicates.py`), verification done with throwaway analysis in the shell. Delegation triggers did not fire (1 file written); the mapping was already established by Step 4 tooling.
- Step 3: direct inline — one new script (`ml/data_cleaning/audit_negatives.py`), built on the clip-timeline insight discovered in the shell. Delegation triggers did not fire (1 file written).

## Next step
Human review of the 51 `rodeado` negatives (4 contact sheets under `reports/negatives/`), then Step 6 (final validation + commit + push). Split decision is settled: keep video-grouped.
