"""Downstream package with lazy exports for task-specific imports."""
from __future__ import annotations

from importlib import import_module
from typing import Dict, Tuple


_EXPORTS: Dict[str, Tuple[str, str]] = {
    "DetectionProbeBundle": ("detection.models", "DetectionProbeBundle"),
    "PyTorchLinearProbe": ("detection.models", "PyTorchLinearProbe"),
    "PyTorchMLPProbe": ("detection.models", "PyTorchMLPProbe"),
    "SizingRegressorBundle": ("sizing.models", "SizingRegressorBundle"),
    "PyTorchSizingRegressor": ("sizing.models", "PyTorchSizingRegressor"),
    "whiten_matrix": ("test_time_adaptation", "whiten_matrix"),
    "unsup_trimmed_bg_stats": ("test_time_adaptation", "unsup_trimmed_bg_stats"),
    "TestTimeSelfCalibrator": ("test_time_adaptation", "TestTimeSelfCalibrator"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, symbol_name = _EXPORTS[name]
    try:
        module = import_module(f".{module_name}", __name__)
    except ImportError:
        module = import_module(f"src.downstream.{module_name}")
    value = getattr(module, symbol_name)
    globals()[name] = value
    return value
