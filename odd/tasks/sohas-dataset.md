# Feature: sohas-dataset

Objective: add the Sohas weapon detection dataset (Univ. Granada, OD-WeaponDetection, CC BY 4.0) to `ml/data_cleaning` as a train-only source of handguns, knives and non-dangerous objects, with its hand-labelled ONP boxes preloaded into the CVAT review.
Branch: `feat/sohas-dataset` (base `feat/exclude-long-weapons`). Delivery: `ask-on-risk`. Tests: `.venv/bin/python -m unittest discover -s ml/data_cleaning/tests -t .`

## Specs

- **S1 Sohas profile.** A profile and pipeline for Sohas (`Sohas_weapon-Detection`: `images/` 5002 + `images_test/` 857 images, VOC xml in `annotations/xmls/` and `annotations_test/xmls/`) so the data cleaning pipeline runs on it.
  User (L1): "arma el perfil de Sohas para ira a la limpieza de datos."
  Class mapping: `pistol` → `arma_de_fuego` (handguns only, PROC-01 "Clases del modelo"); `knife` → `cuchillo`.
  Assumption: the VOC files are staged beside their images in the pipeline's raw folder with hardlinks (no new label-location option); Sohas' own train/test folders are merged (no shared stems).
- **S2 Billete as ONP object 14.** User (L3, after the agent recommended it): "si" to adding `billete` as object 14 of the closed list (confused with a short weapon, detector YOLOE, prompt `banknote`). Appended at the end of the catalog so the existing object order and category ids stay unchanged. `docs/PROC/` stays user-written: the user adds it to PROC-01.
- **S3 Native ONP boxes preloaded in CVAT.** User (L2): "Precargarlas en CVAT (Recomendado)" for the hand-labelled `smartphone`, `monedero`, `tarjeta` (and `billete`, S2) boxes: they enter the pre-annotation as proposals next to the YOLO/YOLOE ones, so they appear drawn in CVAT and the reviewer confirms them; no duplicated boxes. Raw class → object: `smartphone` → `celular`, `monedero` → `billetera`, `tarjeta` → `tarjeta`, `billete` → `billete`. `s05_import_labels` does not import them as native boxes (they arrive only through the reviewed ONP source, D2 of `onp-preannotation`).
- **S4 Train only.** User (L2): "Solo train (Recomendado)": Sohas goes to train only; val and test stay CCTV. Today `s00_split` rejects a dataset without val/test (category coverage check); an opt-in config allows it, and the later stages (s05a … s10, s08b_merge) accept a train-only dataset or the merge is the documented way to use it.

## Tasks

- [x] T1 Catalog: `billete` as object 14 (`common/onp_objects.py`, appended), tests, README object count. S2. Route: inline (small). RED 2 failures + 1 error → GREEN; 10 tests elsewhere pinned 13 objects (counts only) and were updated; suite 927 OK. Commit: see L5.
- [ ] T2 Train-only split: `s00_split` opt-in `require_category_coverage: false`; check and adapt the train-only path through s07/s08/s10/s08b. S4. Route: parallel writer with T3 (several stages, ~100+ lines). Commit: —
- [ ] T3 Native ONP proposals: profile key mapping native VOC classes to ONP objects; `s05a_preannotate` turns them into proposals (detector `native`, confidence 1.0) next to the detector ones; `s05_import_labels` skips those classes instead of failing. S3. Route: parallel writer with T2. Commit: —
- [ ] T4 Sohas profile, pipeline, split and redundancy configs, staging command, profiles/README and main README; real `s00_register` run on the data. S1, S4. Route: inline after T2/T3. Commit: —

## Log

- L1 (2026-12-16, user): "arma el perfil de Sohas para ira a la limpieza de datos."
- L2 (2026-12-16, user, three questions): billete: "¿Crees que ese conjunto es suficiente para ponerle como un nuevo objeto o mejor etiquetar como objeto no peligroso para que en este caso pase?"; native ONP boxes: "Precargarlas en CVAT (Recomendado)"; split: "Solo train (Recomendado)".
- L3 (2026-12-16, user, after the agent explained both billete options give YOLO class 2 and recommended object 14): "si".
- L4 Analysis (explorer map on `feat/exclude-long-weapons`): profile keys in `common/profile.py:38-45`; VOC must sit beside the image (`labels.location` `beside_image` only, `s00_register/application/build_manifest.py:184`, `s05_import_labels/application/import_labels.py:221`); an unmapped VOC class is an error (`import_labels.py:286-290`); `excluded_labels` drops the whole frame; `s00_split` requires every category in train/val/test (`s00_split/application/assign_splits.py:45`). Data checks: 5859 images, no stem shared by `images/` and `images_test/`, no missing xml, extensions jpg/JPG/jpeg, same filesystem as the repo (hardlinks possible). Boxes: pistol 1663, knife 2349, smartphone 893, monedero 644, billete 584, tarjeta 411.
