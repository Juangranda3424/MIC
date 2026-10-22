"""Register stage (s00): build manifest.csv from a folder of videos.

Layers: ``domain`` (pure rules and row model), ``ports`` (contracts),
``adapters`` (ffprobe, filesystem, CSV), ``application`` (use case) and
``cli`` (argument parsing). Run with ``python -m ml.data_cleaning.s00_register``.
"""

from .adapters.csv_manifest import write_manifest
from .adapters.ffprobe_probe import probe_video
from .application.build_manifest import build_manifest, summary_lines
from .domain.categories import UNIFIED_CATEGORIES, unify_category
from .domain.criteria import evaluate_row
from .domain.naming import DEFAULT_NAME_REGEX, parse_name
from .domain.video_record import COLUMNS, VideoRecord
from .ports import ProbeResult, VideoProbe

__all__ = [
    "COLUMNS", "DEFAULT_NAME_REGEX", "ProbeResult", "UNIFIED_CATEGORIES", "VideoProbe",
    "VideoRecord", "build_manifest", "evaluate_row", "parse_name", "probe_video",
    "summary_lines", "unify_category", "write_manifest",
]
