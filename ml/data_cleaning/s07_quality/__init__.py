"""Quality stage (s07): dataset quality metrics, HTML report and gates before training.

Layers: ``domain`` (records, metric functions, config, gate rules), ``ports``
(edge meter contract), ``adapters`` (JSON inputs and atomic outputs, Pillow
edge density, HTML report), ``application`` (join inputs, compute metrics,
evaluate gates, summary) and ``cli``. Run with
``python -m ml.data_cleaning.s07_quality``.
"""

from .application.build_quality import QualityInputs, QualityResult, build_quality, summary_lines
from .domain.config import GATE_IDS, GateSpec, QualityConfig
from .domain.errors import QualityError
from .domain.gates import GateResult, blocking_failed, evaluate_gates, gate_summary

__all__ = [
    "GATE_IDS", "GateResult", "GateSpec", "QualityConfig", "QualityError", "QualityInputs",
    "QualityResult", "blocking_failed", "build_quality", "evaluate_gates", "gate_summary",
    "summary_lines",
]
