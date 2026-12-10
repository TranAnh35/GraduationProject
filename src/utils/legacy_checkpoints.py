"""
Compatibility aliases for artifacts pickled under the pre-restructure module path.

Before the consolidation, every experiment checkpoint pickled its config dataclass as
``src.PECT_JEPA.cross_condition.configs.config.CrossConditionConfig`` (torch stores the
class by import path).  The direction packages were folded into ``src/`` and that tree is
gone, so ``torch.load(..., weights_only=False)`` now raises ``ModuleNotFoundError`` on any
checkpoint produced before the move - including the EXP-70 artifact pinned by
``tests/test_model_contract.py``.

``register_legacy_module_aliases()`` installs ``sys.modules`` aliases from the old dotted
paths to the current ones, so old artifacts keep loading without resurrecting the deleted
directories.  It is idempotent and never raises: a missing target simply leaves the alias
unregistered and the caller sees the original import error.

Usage:

    from utils.legacy_checkpoints import register_legacy_module_aliases
    register_legacy_module_aliases()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
"""

from __future__ import annotations

import importlib
import sys

# Legacy dotted path -> current dotted path.  Parents come first so that
# ``sys.modules`` is populated top-down.
_ALIASES: tuple[tuple[str, str], ...] = (
    ("src.PECT_JEPA", "src"),
    ("src.PECT_JEPA.cross_condition", "src"),
    ("src.PECT_JEPA.cross_condition.configs", "src.configs"),
    ("src.PECT_JEPA.cross_condition.configs.config", "src.configs.config"),
)

_registered = False


def register_legacy_module_aliases() -> None:
    """Install ``sys.modules`` aliases for pre-restructure pickled module paths."""
    global _registered
    if _registered:
        return
    for legacy, current in _ALIASES:
        if legacy in sys.modules:
            continue
        try:
            sys.modules[legacy] = importlib.import_module(current)
        except Exception:
            # Target missing: leave the legacy name unregistered so the original
            # ModuleNotFoundError still surfaces at the call site.
            continue
    _registered = True


__all__ = ["register_legacy_module_aliases"]
