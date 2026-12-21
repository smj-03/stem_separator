"""Pipeline ewaluacji modeli separacji na zbiorze MUSDB18-HQ."""

from stemsep.evaluation.metrics import (
    BSS_METRICS,
    FOUR_STEM_TARGETS,
    METRICS,
    TWO_STEM_TARGETS,
    EvalMode,
    ModeOption,
    compute_si_sdr,
    evaluate_estimates,
    prepare_estimates,
    resolve_mode,
)
from stemsep.evaluation.report import (
    comparison_table,
    generate_charts,
    generate_report,
    load_results,
    render_markdown,
)
from stemsep.evaluation.resources import ResourceMonitor, ResourceStats
from stemsep.evaluation.runner import (
    COLUMNS,
    evaluate,
    evaluate_track,
    load_tracks,
    output_csv_path,
    pending_tracks,
    realtime_factor,
    release_memory,
    summarize_model,
)

__all__ = [
    "BSS_METRICS",
    "COLUMNS",
    "FOUR_STEM_TARGETS",
    "METRICS",
    "TWO_STEM_TARGETS",
    "EvalMode",
    "ModeOption",
    "ResourceMonitor",
    "ResourceStats",
    "comparison_table",
    "compute_si_sdr",
    "evaluate",
    "evaluate_estimates",
    "evaluate_track",
    "generate_charts",
    "generate_report",
    "load_results",
    "load_tracks",
    "output_csv_path",
    "pending_tracks",
    "prepare_estimates",
    "realtime_factor",
    "release_memory",
    "render_markdown",
    "resolve_mode",
    "summarize_model",
]
