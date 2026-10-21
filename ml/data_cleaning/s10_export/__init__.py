"""Stage 10: export a materialized dataset as a versioned, documented YOLO dataset.

Writes ``data.yaml``, ``DATASET_CARD.md``, ``checksums.sha256`` and
``export_meta.json`` next to the ``s08_materialize`` tree after a structural
validation. Run ``python -m ml.data_cleaning.s10_export --help``.
"""
