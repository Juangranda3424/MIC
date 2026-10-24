"""Adapter: read one s08 dataset folder (marker, leakage report, index, data.yaml, file presence)."""

from __future__ import annotations

import json
from pathlib import Path

from ...common.csv_io import read_rows
from ...s08_materialize.adapters.output_tree import MARKER
from ...s08_materialize.application.materialize import OUTPUT_COLUMNS
from ..domain.merge import SourceData, data_yaml_names


def read_source(name: str, path: Path) -> SourceData:
    """Read what the merge needs from ``path``; absent files are left as None / False.

    Raises:
        OSError: A present file cannot be read.
        ValueError: Invalid JSON or an index without the s08 columns.
    """
    report_path, index_path, yaml_path = (path / "leakage_report.json",
                                          path / "materialized_index.csv", path / "data.yaml")
    report = (json.loads(report_path.read_text(encoding="utf-8"))
              if report_path.is_file() else None)
    rows = (read_rows(index_path, OUTPUT_COLUMNS, f"{name} materialized index")
            if index_path.is_file() else None)
    yaml_names = (data_yaml_names(yaml_path.read_text(encoding="utf-8"))
                  if yaml_path.is_file() else None)
    missing = [rel for row in rows or [] for rel in (row["image_rel_path"], row["label_rel_path"])
               if not (path / rel).is_file()]
    return SourceData(name=name, path=str(path), marker=(path / MARKER).is_file(),
                      report=report, rows=rows, yaml_names=yaml_names, missing_files=missing)
