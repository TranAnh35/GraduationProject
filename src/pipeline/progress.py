"""Compatibility alias: the display implementation lives in `src.utils.progress`.

Why a shim instead of an import rewrite: eleven modules in this package import the
display as a sibling (`from .progress import ...`), and the repository has two import
modes - `src.pipeline.*` from the unit suite and a bare top-level `pipeline.*` from
`run_pipeline.py verify`. A `from ..utils.progress import ...` in each of them needs a
try/except ladder in every file; a single alias keeps both modes working.

`src.evaluation.*` must import `src.utils.progress` directly (it is a lower layer -
see audit/lint_import_boundaries.py). New code should do the same; this module exists
only so the pipeline keeps working.
"""
from __future__ import annotations

try:
    from ..utils.progress import *  # noqa: F401,F403
    from ..utils.progress import __all__ as _ALL
    from ..utils import progress as _impl
except ImportError:  # legacy top-level ``pipeline.*`` imports
    from utils.progress import *  # noqa: F401,F403
    from utils.progress import __all__ as _ALL
    from utils import progress as _impl

__all__ = list(_ALL)


def __getattr__(name: str):
    """Delegate anything not re-exported (notably the live `_display` global)."""
    return getattr(_impl, name)
