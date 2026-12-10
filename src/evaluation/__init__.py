"""Evaluation package with lazy legacy exports.

Keeping this module lightweight lets callers import focused modules such as
``evaluation.metrics`` without eagerly loading legacy cross-condition
extractors whose relative imports require the full ``src`` package.
"""
from __future__ import annotations

from importlib import import_module
from typing import Dict, Tuple


_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CScanFeatureExtractor": ("cscan_extractor", "CScanFeatureExtractor"),
    "DownstreamBenchmarkSuite": ("downstream_benchmarks", "DownstreamBenchmarkSuite"),
    "plot_cscan_anomaly_map": ("visualizations", "plot_cscan_anomaly_map"),
    "plot_probability_heatmap": ("visualizations", "plot_probability_heatmap"),
    "plot_sizing_calibration": ("visualizations", "plot_sizing_calibration"),
    "plot_training_curves": ("visualizations", "plot_training_curves"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    """Load a legacy public symbol only when it is requested."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module_name, symbol_name = _EXPORTS[name]
    try:
        module = import_module(f".{module_name}", __name__)
    except ImportError:
        # Legacy callers may put cross_condition directly on sys.path. In that
        # mode, use the canonical package path for modules with parent imports.
        canonical = f"src.evaluation.{module_name}"
        module = import_module(canonical)
    value = getattr(module, symbol_name)
    globals()[name] = value
    return value
