# Feature: exclude-long-weapons

Objective: keep long firearms out of the training data of `ml/data_cleaning`, so the model detects only handguns and knives.

## Problem and why

The thesis scope was narrowed (user, 2026-11-26): firearms means small handguns only, plus knives. The pipeline still maps `Machine_Gun` (UCLM) and `Short_rifle` (UCLM, Mock Attack) to `arma_de_fuego`.

User: "armas de fuego y cuchillos, pero las ermas de fuego, solo con pistolas pequeñas." and "sacalo".

## Scope

- Any frame showing a long firearm is excluded entirely (never kept as background or negative, which would teach the model that a weapon is background).
- A video whose category is a long firearm (UCLM `Machine_Gun`) is excluded entirely.
- A frame with both a handgun and a long firearm is excluded entirely.
- Exclusion is configured in the dataset profiles and stays traceable (counts and reason recorded).
- Out of scope: `docs/PROC/` (user-owned), renaming the `arma_de_fuego` class, the thesis text.

## Tasks

- [x] T1 Add profile-driven exclusion of long firearm labels and apply it from registration to export, with tests.
- [ ] T2 Update profiles, dataset cards and READMEs; report the `docs/PROC/` lines the user must update.

## Acceptance criteria

- No materialized or exported image comes from an excluded video or a frame with a long firearm box.
- Excluded counts are visible in stage outputs.
- The `ml/data_cleaning` test suite passes.

## Routing and delivery

- Route: delegated direct, one writer (2+ non-trivial files).
- Branch `feat/exclude-long-weapons`, stacked on `feat/onp-12-take-object`, in a sibling worktree.
- Delivery strategy: `ask-on-risk`.

## Progress and evidence

- Baseline: `python3 -m unittest discover -s ml/data_cleaning/tests -t .` -> 893 tests OK.
- T1 design: optional profile key `excluded_labels` (raw label -> reason), disjoint from `category_map`. `s00_register` excludes videos with an excluded raw label (so `s00_split` never assigns them and `s01_extract` never extracts them); `s05_import_labels` marks frames `excluded` (video label, or any box of an excluded label) with no boxes; `s06`, `s07`, `s08` skip them and `s07`/`s08`/`s10` report the counts. `s07`/`s08` require the new `exclusion_reason` column, so older label versions are rejected.
- T1 freeze rule: a frozen test video that is now excluded still fails `s00_split`; the message names it. The freeze is never relaxed or rewritten automatically.
- T1 RED: 923 tests, 12 failures and 14 errors (the new behaviour missing). GREEN: 923 tests OK.
