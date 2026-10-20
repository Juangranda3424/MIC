"""Calibration of the extract flag thresholds (blurry, dark, saturated).

``sample`` draws kept frames stratified by camera into a CSV plus an HTML
grid for judging by hand; ``fit`` reads the judged CSV and proposes one
threshold per flag (``--write`` stores them in extract_config.json). Run
with ``python -m ml.data_cleaning.extract.calibrate {sample,fit}``.
"""
