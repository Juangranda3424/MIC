# Feature: stage0-split-freeze

## Objective
Close stage 0 of the curation flow: record license/consent per video, assign every location group to train/val/test, freeze the test set, and check automatically that no group leaks across splits.

## Problem / why
Splitting after labeling lets labeling decisions leak test information into training. UCLM frames from one location must never appear in two splits (Folkman et al., 2025; Ruiz-Santaquiteria et al., 2024).

## Decisions (user-confirmed 2026-10-20)
- Split by location: train P1, P3, P5 · val P4 · test P2 (279 / 50 / 68 accepted videos).
- Known limitation: subject V1 appears in all locations, so person-level separation is impossible with UCLM; test only has camera C1.
- Future own-recording locations are assigned as whole groups with the same rule.
- UCLM license: CC BY-NC 3.0 (Mendeley Data listing).

## Scope
- `ml/data_cleaning/register/` (license column + criterion)
- New stage package `ml/data_cleaning/split/`
- Split config (JSON; pyyaml is not installed)
- Tests under `ml/data_cleaning/tests/`
- `docs/PROC/PROC-01-limpieza-datos.md`, `ml/data_cleaning/README.md`

## Out of scope
`session_date` and `event_windows` (need own recordings / manual timing); frame extraction.

## Tasks
- [x] T1 Add `license_or_consent` to the manifest (`--license` CLI arg applied per run) and exclusion criterion `missing_license`. Route: delegated writer.
- [x] T2 New `split` stage: assign groups from config, write `split_assignment.csv`, freeze test, leakage/coverage checks. Route: delegated writer (stopped by user after code/tests), finished inline by parent (runs, README, commit).
- [x] T3 Document the split, the freeze and the limitations in PROC-01. Route: inline (single passive doc section). Evidence: structural readback; counts match the T2 run.

## Acceptance criteria
- Every accepted video has exactly one split; an unassigned location fails the run.
- No location in more than one split; every category present in every split.
- Changing test membership after freezing fails unless explicitly unfrozen.
- All tests pass: `.venv/bin/python -m unittest discover -s ml/data_cleaning/tests -t .`

## Delivery
Strategy: ask-on-risk. Forecast ~500 authored lines; split into PRs if over budget.

## Progress / evidence
- T1 (route: delegated writer; trigger: 2+ non-trivial files). RED: 49 tests, 3 failures + 19 errors (new column/criterion missing). GREEN: `.venv/bin/python -m unittest discover -s ml/data_cleaning/tests -t .` → Ran 49, OK. Commit: see git log (`feat(ml): record license or consent per video in the manifest`).

- T2: suite `Ran 83 tests, OK`. Register with `--license "CC BY-NC 3.0"`: 397 accepted. Split run: train 279 (70.3%), val 50 (12.6%), test 68 (17.1%), exit 0; warnings V1 in all splits, C2 missing from val/test. Frozen test: 68 videos in `split/config/split_groups.json`. Negative checks (exit 1): tampered freeze, empty val (category missing), unassigned P5.

## Next step
Stage 0 done. Next curation stage: frame extraction with technical flags (stage 1).
