"""Data module exports for Cross-Condition PECT-JEPA.

`paired_dataset` is re-exported lazily (same pattern as `evaluation/__init__.py`).
It imports torch and tqdm, so an eager re-export meant that `import src.data.waveform_io`
- the numpy-only normalisation helpers - dragged the whole training stack in. Tests and
CI that only need preprocessing/splits/topologies no longer pay for it.
"""
from __future__ import annotations

from importlib import import_module
from typing import Dict, Tuple

from .preprocessing import CanonicalCoordinateTransformer, load_canonical_cscan_from_tdms
from .split import (
    ConditionMetadata,
    filter_base_domain_files,
    get_canonical_train_val_test_splits,
    get_dataset_condition_metadata,
    is_base_domain_file,
)
from .topologies import ConcentricStarTopology

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "PairedPECTDataset": ("paired_dataset", "PairedPECTDataset"),
}

__all__ = [
    "CanonicalCoordinateTransformer",
    "load_canonical_cscan_from_tdms",
    "ConcentricStarTopology",
    "ConditionMetadata",
    "get_dataset_condition_metadata",
    "filter_base_domain_files",
    "is_base_domain_file",
    "get_canonical_train_val_test_splits",
    *_EXPORTS,
]


def __getattr__(name: str):
    """Load a torch-backed export only when it is actually requested."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, symbol_name = _EXPORTS[name]
    try:
        module = import_module(f".{module_name}", __name__)
    except ImportError:
        # Legacy callers may put src/ directly on sys.path.
        module = import_module(f"src.data.{module_name}")
    value = getattr(module, symbol_name)
    globals()[name] = value
    return value
