"""Executable import boundaries for `src/` (replaces the prose "keep the layers clean").

Two rules, checked with `ast` only: stdlib, the package is never imported.

R1 entry-only
    `pipeline.cli` orchestrates the whole pipeline, so no module inside `src/` may
    import it; the entry scripts (`run_pipeline.py`, `train.py`, ...) call it.

R2 layering
    configs, utils (0) < data (1) < models, evaluation (2) < downstream (3)
    < pipeline (4).  A module may import its own package or any lower level; an
    import of a *higher* level is the inversion that broke `deployment -> pipeline`
    before the 2026 consolidation.

The inversions that exist today are pinned in `BASELINE` with the reason they are
tolerated.  The ratchet fails on a new inversion **and** on a stale BASELINE entry,
so this list can only shrink.

Usage:
    python lint_import_boundaries.py [--root REPO]
Exit codes: 0 = no new inversion, 1 = a new inversion or a stale baseline entry.
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ENTRY_ONLY = "pipeline.cli"
LEVELS = {
    "configs": 0,
    "utils": 0,
    "data": 1,
    "models": 2,
    "evaluation": 2,
    "downstream": 3,
    "pipeline": 4,
}

# "<module> -> <imported package>": why the inversion is tolerated today.
BASELINE = {
    "src.downstream.feature_uda -> pipeline":
        "legacy UDA feature path reuses pipeline.evaluation helpers",
    "src.evaluation.checkpoint_registry -> pipeline":
        "the registry resolves upstream run directories through pipeline paths",
    "src.evaluation.cscan_extractor -> pipeline":
        "display-only import of pipeline.progress (rich bar); move it to utils/",
    "src.evaluation.downstream_benchmarks -> downstream":
        "evaluation scores the downstream heads (layer 2 vs 3)",
    "src.evaluation.metrics -> pipeline":
        "display-only import of pipeline.progress (rich bar); move it to utils/",
    "src.evaluation.score -> pipeline":
        "score() is invoked by the pipeline and shares its path helpers",
    "src.models.legacy_inference -> pipeline":
        "legacy checkpoint loader reuses the pipeline config",
}


def module_name(path: Path, root: Path):
    """Return (dotted module name, is_package) for a file under `root`."""
    parts = list(path.relative_to(root).with_suffix("").parts)
    is_package = parts[-1] == "__init__"
    if is_package:
        parts = parts[:-1]
    return ".".join(parts), is_package


def resolve(module: str, is_package: bool, node):
    """Absolute dotted targets of an `import`/`from` node (relative levels included)."""
    if isinstance(node, ast.Import):
        return [alias.name for alias in node.names]
    if not getattr(node, "level", 0):
        return [node.module or ""]
    parts = module.split(".")
    if not is_package:
        parts = parts[:-1]
    if node.level > 1:
        parts = parts[: -(node.level - 1)]
    base = ".".join(parts)
    target = node.module or ""
    if base and target:
        return [f"{base}.{target}"]
    return [base or target]


def package_of(module: str):
    """Top-level `src` package a dotted module belongs to, or None for entries."""
    parts = [p for p in module.split(".") if p]
    if not parts:
        return None
    if parts[0] == "src":
        return parts[1] if len(parts) > 1 and parts[1] in LEVELS else None
    return parts[0] if parts[0] in LEVELS else None


def audit(root: Path, baseline=None):
    """Return {"files", "violations", "new", "stale", "baseline"} for a checkout."""
    baseline = dict(BASELINE if baseline is None else baseline)
    src = Path(root) / "src"
    files = 0
    found: dict[str, list[tuple[int, str, str]]] = {}
    for path in sorted(src.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        files += 1
        module, is_package = module_name(path, root)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        own = package_of(module)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            for target in resolve(module, is_package, node):
                if not target:
                    continue
                qualified = target if target.split(".")[0] == "src" else f"src.{target}"
                if qualified == "src." + ENTRY_ONLY or qualified.startswith("src." + ENTRY_ONLY + "."):
                    # Entry scripts live at the src root (own is None) and are the only
                    # legitimate callers; a module in a package must not reach the CLI.
                    if own is not None:
                        found.setdefault(f"{module} -> {ENTRY_ONLY}", []).append(
                            (node.lineno, target, "entry-only"))
                    continue
                theirs = package_of(target)
                if theirs is None or own is None or theirs == own:
                    continue
                if LEVELS[theirs] > LEVELS[own]:
                    found.setdefault(f"{module} -> {theirs}", []).append(
                        (node.lineno, target, "layering"))
    return {
        "files": files,
        "violations": found,
        "new": {k: v for k, v in found.items() if k not in baseline},
        "stale": {k: v for k, v in baseline.items() if k not in found},
        "baseline": baseline,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args(argv)
    result = audit(Path(args.root).resolve())
    for key, hits in sorted(result["new"].items()):
        for line, target, kind in hits:
            print(f"NEW {kind.upper():10} {key}  ({target} at line {line})")
    for key in sorted(result["stale"]):
        print(f"STALE BASELINE  {key}  (gone; delete it from BASELINE)")
    if result["new"] or result["stale"]:
        print(
            f"FAIL: {len(result['new'])} new inversion(s), "
            f"{len(result['stale'])} stale baseline entr(ies)",
            file=sys.stderr,
        )
        return 1
    print(
        f"OK: {result['files']} module(s), "
        f"{len(result['baseline'])} pinned inversion(s), no new ones"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
