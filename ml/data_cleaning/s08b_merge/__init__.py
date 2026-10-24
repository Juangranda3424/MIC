"""Merge stage (s08b): several s08_materialize datasets into one tree, with combined leakage checks.

Layers: ``domain`` (source spec, preconditions, collisions, merged frames),
``adapters`` (read an s08 folder, marker-guarded output), ``application``
(check → s08 leakage checks on the union → hardlink tree + index) and
``cli``. Run with ``python -m ml.data_cleaning.s08b_merge``.
"""

from .application.merge import MergePlan, build_report, plan_merge, write_merge
from .domain.errors import MergeError
from .domain.merge import SourceData, parse_source_spec

__all__ = ["MergeError", "MergePlan", "SourceData", "build_report", "parse_source_spec",
           "plan_merge", "write_merge"]
