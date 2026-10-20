# Feature: register-stage-architecture

## Objective
Make the video registration stage (`s00_register`) apply the PROC-01 acceptance criteria on every run and restructure it into a layered package that a future data-cleaning application can reuse.

## Scope
- `ml/data_cleaning/s00_register.py` (kept as a thin compatibility entry point)
- New package `ml/data_cleaning/register/`
- Tests under `ml/data_cleaning/tests/`
- `ml/data_cleaning/README.md`

## Constraints
- `python -m ml.data_cleaning.s00_register` must keep working with the same arguments and output.
- Domain rules (naming, criteria) must be pure: no ffprobe, filesystem or CSV access.
- Every public function has a docstring (purpose, inputs, outputs).
- Test runner: `.venv/bin/python -m unittest discover -s ml/data_cleaning/tests -t .` (pytest is not installed).

## Tasks
- [x] T1 Add ffprobe columns, `status`, `exclusion_reason` and `evaluate_row` to s00_register. Route: delegated (2 files + tests). Evidence: RED 13 new tests failing → GREEN 29 tests OK.
- [x] T2 Restructure into `register/` package (domain, ports, adapters, application, cli) with docstrings; keep `s00_register.py` as shim; mirror tests by layer. Route: delegated (multi-file writer). Evidence: `unittest discover` 31 tests OK (29 moved + numeric-string criteria case + shim smoke test); both `--help` entry points exit 0; manifest CSV and stdout summary byte-identical to T1 on a 7-video fixture covering every status (pre/post diff); domain imports only `re`, `dataclasses`, `collections.abc`.

## Acceptance criteria
- All existing and new tests pass.
- Manifest output is byte-identical in columns/order to T1.

## Next step
Commit T2 work unit (coordinator), then native review assessment.
