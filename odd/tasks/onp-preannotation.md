# Feature: onp-preannotation

Objective: add `objeto_no_peligroso` (ONP) pre-annotation (YOLO COCO + YOLOE, SAM 3 fallback) to `ml/data_cleaning`, with mandatory human review, merged into the label table of every dataset, plus a per-object inventory that drives the own recordings. Branches: stacked, one per task, `feat/onp-0N-<name>` on top of the previous one, starting from `main` (d7392be). Delivery: `ask-on-risk` → `chain_strategy=stacked-to-main` (user, 2026-10-27; forecast ~2300 authored lines); one PR per task, target `main` (verified `origin/HEAD -> origin/main`). Tests: `.venv/bin/python -m unittest discover -s ml/data_cleaning/tests -t .`

## Specs

- **S1 Placement.** A new stage runs after `s02_redundancy` and before `s05_import_labels` on the kept frames (with the redundancy index, only `selected == true`). Its outputs are proposals: they never reach `s05_import_labels`/`s08_materialize` without human review. Name: `s05a_preannotate` (assumption: `s05b` stays reserved for trained-model pseudo-labels, `s04` for the manual guide).
  User request (L1): "revisa dónde encaja una etapa de preanotación (YOLO COCO + YOLOE) en el pipeline de ml/data_cleaning"
- **S2 Every dataset.** Pre-annotation and review apply to UCLM, Mock Attack and own recordings.
  User (L2): "Todo, ya que todos estos datos se van a utilizar para poder entrenar el modelo, así que deberían estar etiquetados también los datasets públicos."
  PROC-01: "De acuerdo con Ultralytics (s. f.-a), "todas las instancias de todas las clases en todas las imágenes deben estar etiquetadas", por lo que cada imagen se anotó de forma completa: se etiquetó toda instancia de un objeto de la lista presente en la imagen, esté o no en manos de una persona."
- **S3 Closed object list and detector per object.** One catalog (single source, like `common/categories.py`) holds the 13 objects, their detector and query. Every detection is remapped to `objeto_no_peligroso` and keeps the object as subtype metadata.
  PROC-01 table "Preanotación (YOLO COCO / YOLOE; SAM 3 si YOLOE no alcanza el umbral)": Celular — YOLO (COCO); Billetera — YOLOE; Llaves — YOLOE; Botella — YOLO (COCO); Control remoto — YOLO (COCO); Linterna — YOLOE; Tarjeta — YOLOE; Secador — YOLO (COCO); Taladro — YOLOE; Paraguas — YOLO (COCO); Escoba — YOLOE; Bastón — YOLOE; Trípode — YOLOE.
  PROC-01: "Los objetos presentes en COCO se detectaron con un modelo YOLO preentrenado en ese conjunto y se reasignaron a la clase objeto no peligroso. Los objetos ausentes de COCO se detectaron con YOLOE, un modelo de vocabulario abierto guiado por texto (Wang et al., 2025), usando como indicación el nombre de cada objeto de la lista."
  Assumption: COCO class names `cell phone`, `bottle`, `remote`, `hair drier`, `umbrella`; YOLO COCO runs filtered to those 5 classes only.
- **S4 SAM 3 fallback.** PROC-01: "Para cada objeto se revisó manualmente una muestra de ___ imágenes; cuando YOLOE detectó menos del ___ % de las instancias presentes, ese objeto se preanotó con SAM 3 (Carion et al., 2025), con la misma indicación de texto, y sus máscaras se convirtieron en cajas delimitadoras." Sample size and threshold are blank in PROC-01 (D4).
- **S5 Mandatory review.** PROC-01: "Todas las preanotaciones se revisaron manualmente antes del entrenamiento." Reviewed ONP labels are the only ONP input of `s05_import_labels`; the review tool and exchange format are D1.
- **S6 Two label sources in s05.** `s05_import_labels` combines the dataset's native labels (weapons: UCLM COCO, Mock Attack VOC) with the reviewed ONP labels; `boxes.csv` records each box's source and its original class / ONP subtype. PROC-01: "el subtipo original se conservó como metadato para evaluar el desempeño por tipo de arma." (today `boxes.csv` has no original-class column).
- **S7 Background only after ONP review.** A frame is `negative` or `empty` only when its ONP review is confirmed; a frame without confirmed ONP review is not background. The video category (`sin_objeto`) no longer decides alone that a frame has no boxes. Behavior when a dataset has no ONP review yet: D2.
- **S8 Inventory and gaps.** Report reviewed ONP instances per object x split x dataset and list the objects below a minimum (D3), so the own recordings complement the public datasets.
  User (L3): "aun no tenemos anotados, eso seria en base a los objetos que tengamos con esto datasets par apoder complementarlos"
- **S9 Isolated dependencies.** `ultralytics`/`torch` (and SAM 3) are imported only inside the pre-annotation adapters; every other stage and the test suite keep running with stdlib + numpy + Pillow (tests use a fake detector).
- **S10 Traceability.** The pre-annotation run records models, weights hash, prompts, class filter and confidence threshold in its `meta.json`; `s10_export` lists them in the dataset card processing steps.
- **S11 (proposal, not user-confirmed) ONP/weapon overlap check.** `s07_quality` warns on ONP boxes that overlap a weapon box above an IoU threshold.
- **S12 (proposal, not user-confirmed) Object per own take.** Own `ONP` takes record which object was used (sidecar CSV → manifest column); the inventory flags an `ONP` take whose declared object has no reviewed instance.
- **Constraint.** `docs/PROC/` is written by the user; agents never edit it (blanks `___`, the "Instancias" column and the pending notes are filled by the user from the reports).

### Open decisions
- D1 Review tool and exchange format (CVAT, Label Studio, or a page on `common/review_server.py`); COCO import/export assumed.
- D2 `s05` without an ONP review for a dataset: block (frames `unlabeled`) or keep today's behavior behind an explicit flag.
- D3 Minimum reviewed instances per object and split for S8.
- D4 SAM 3 sample size and YOLOE recall threshold (PROC-01 blanks).
- D5 Runtime: install `ultralytics` in `.venv` or a separate env; COCO weights (size) and YOLOE weights; confidence threshold; GPU availability.

## Tasks

- [x] T1 ONP catalog `common/onp_objects.py` (13 objects, Spanish id, detector, COCO class / YOLOE prompt, subtype id) + tests. S3. Route: inline. RED: ImportError (1 error) → GREEN: 7 tests OK; suite 652 → 659 OK. Branch `feat/onp-01-catalog`. Commit: see L9.
- [ ] T2 Stage `s05a_preannotate`: domain (detection → proposal, remap to ONP + subtype, clip, conf filter), `Detector` port, ultralytics YOLO COCO and YOLOE adapters (lazy import), outputs (COCO proposals per dataset, `proposals.csv`, `meta.json`), CLI, README; tests with a fake detector. S1, S2, S3, S9, S10. Route: inline (single unit). Risk: item 5 (new dependency). Commit: —
- [ ] T3 Review exchange: export proposals to the review tool, import reviewed labels + per-frame review status. S5. Blocked on D1. Commit: —
- [ ] T4 `s05_import_labels` second source: reviewed ONP input, box `source` + `original_class`/subtype columns, S7 frame states; s07/s08 readers updated. S6, S7. Blocked on D2. Risk: item 3 (`frames.csv`/`boxes.csv` contract read by s07/s08/s10). Own commit. Commit: —
- [ ] T5 Inventory and gap report (per object x split x dataset, objects below minimum). S8. Blocked on D3. Commit: —
- [ ] T6 Orchestrator + export: stage in `run/` (optional, checkpoint for review), `s10_export` processing row and card. S1, S10. Commit: —
- [ ] T7 SAM 3 fallback adapter for objects under the YOLOE threshold. S4. Blocked on D4. Commit: —
- [ ] T8 (proposal) ONP/weapon overlap warning in `s07_quality`. S11. Blocked on user confirmation. Commit: —
- [ ] T9 (proposal) Object per own take: sidecar CSV → manifest column, inventory cross-check. S12. Blocked on user confirmation. Commit: —

## Log

- L1 (2026-10-27, user): "Lee la sección 'Definición de clases y etiquetado' de PROC-01 y revisa dónde encaja una etapa de preanotación (YOLO COCO + YOLOE) en el pipeline de ml/data_cleaning, sin tocar código todavía."
- L2 (2026-10-27, user, asked whether public datasets are included): "Todo, ya que todos estos datos se van a utilizar para poder entrenar el modelo, así que deberían estar etiquetados también los datasets públicos."
- L3 (2026-10-27, user, asked whether own ONP takes record the object): "aun no tenemos anotados, eso seria en base a los objetos que tengamos con esto datasets par apoder complementarlos"
- L4 (2026-10-27, user): "armas las tarear y activa ODD"
- L5 Analysis: current order `s00_register → s00_split → s01_extract → s02_redundancy → s05_import_labels → s07_quality → s08_materialize → s10_export` (`run/pipeline.py:27`). `s05_import_labels` reads one label source per dataset (COCO `beside_video` or VOC `beside_image`) and marks a `sin_objeto` frame without labels `negative`; `boxes.csv` (`BOX_COLUMNS`, `s05_import_labels/application/import_labels.py:48`) has `class_name` (unified) but no original class. `ultralytics` is not in `.venv`; `yolov8n.pt` exists at the repo root (partner code). Video categories come from metadata in `s00_register` (folder / name code), never from a model; metadata cannot give boxes nor incidental objects, so pre-annotation itself is the inventory. Order of work agreed in conversation: pre-annotate + review public datasets → inventory → record own takes for the gaps.
- L6 Next: create branch `feat/onp-preannotation`, then T1 → T2 (not blocked); T3-T5 and T7 wait on D1-D4.
- L7 (2026-10-27, user): "Sí, continúa, pero por cada tarea quiero que tú me ayudes a determinar qué se hizo en esa tarea y cómo yo lo puedo verificar que esté bien hecho. Claro, dame comandos, dame los pasos bien explicados para también poder saber. Me imagino que vas a tener que utilizar agentes para poder dividir estas tareas que te digo. Uno que haga esa tarea y otro que me explique. ¿Qué?"
  Decision: every task closes with a "what was done / how to verify" guide (commands + expected output) given in chat and summarized here. No separate explainer agent (the parent holds the context); an independent verifier only where a task names a high-risk item (T4, T2 dependency).
- L8 T1 done on branch `feat/onp-preannotation` (from `main` d7392be). Files: `ml/data_cleaning/common/onp_objects.py`, `ml/data_cleaning/tests/common/test_onp_objects.py`, README `common/` lines. Assumption to confirm: English YOLOE prompts (`wallet`, `keys`, `flashlight`, `card`, `power drill`, `broom`, `walking cane`, `tripod`). Verify: `.venv/bin/python -m unittest ml.data_cleaning.tests.common.test_onp_objects -v` (7 OK); full suite 659 OK. Commit waits for the delivery (chain) choice: forecast > 400 lines.
- L9 (2026-10-27, user, oversized-delivery menu): chose "Cadena apilada hacia main (Recomendado)" → `stacked-to-main`. Branch renamed to `feat/onp-01-catalog`; slice PR1 = T1 (catalog + this feature document).
