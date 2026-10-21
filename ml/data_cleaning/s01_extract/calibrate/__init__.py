"""Calibration of the extract flag thresholds (blurry, dark, saturated).

``sample`` draws kept frames from train + val (by default) stratified by
camera into a CSV; ``review`` serves a local page (127.0.0.1 only) to judge
them in the browser; ``fit`` reads the judged CSV and proposes one threshold
per flag (``--write`` stores them in extract_config.json). Run with
``python -m ml.data_cleaning.s01_extract.calibrate {sample,review,fit}``.
"""
