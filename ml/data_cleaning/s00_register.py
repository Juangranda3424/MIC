"""Compatibility entry point for stage 0; the implementation lives in ``register/``.

``python -m ml.data_cleaning.s00_register`` behaves exactly like
``python -m ml.data_cleaning.register`` (same arguments, output and exit codes).
"""

from __future__ import annotations

import sys

from ml.data_cleaning.register import (  # noqa: F401  (re-exported API)
    COLUMNS, DEFAULT_NAME_REGEX, ProbeResult, VideoProbe, VideoRecord,
    build_manifest, evaluate_row, parse_name, probe_video, write_manifest,
)
from ml.data_cleaning.register.adapters.ffprobe_probe import parse_fps  # noqa: F401
from ml.data_cleaning.register.cli import main, parse_args, print_summary  # noqa: F401

if __name__ == "__main__":
    sys.exit(main())
