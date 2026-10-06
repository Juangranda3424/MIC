# Colab notebook restructure

## Goal
Restructure `notebooks/train_colab.ipynb` using software engineering best practices while preserving the current training flow.

## Scope
- Keep the notebook focused on Colab orchestration.
- Centralize configuration in one cell.
- Remove transient outputs/debug cells.
- Avoid publishing/pushing from the training notebook.
- Keep reusable training logic in repository scripts under `ml/scripts/`.

## Tasks

- [x] Restructure notebook cells by responsibility.
  - Evidence: `notebooks/train_colab.ipynb` now has 20 clean cells: 9 code cells and 11 markdown cells, organized as configuration, Drive setup, dataset download/extraction, repository setup, environment validation, conversion/validation, training, result confirmation, optional inference, and publication note.
- [x] Validate notebook JSON and key configuration references.
  - Evidence: local JSON/AST validation passed for all code cells; all outputs and execution counts are cleared; no `git push`, shell bang Git publish cell, or `EPOCHS = 1` override remains.

## Decisions
- Only `notebooks/train_colab.ipynb` is in scope for the first step.
- The root `train_colab.ipynb` copy is left untouched unless explicitly requested.
- No commit will be created without explicit user approval.
- Default model in the cleaned notebook is `yolo26n.pt`; it remains configurable via `MODEL` in the first code cell.

## Evidence
- Validation command: parsed every code cell with Python `ast.parse` from the notebook JSON.
- Result: `cells=20`, `code_cells=9`, `errors=[]`.
