"""Executable doc budget: the only narrative Markdown allowed in cross_condition.

Replaces the prose rule "keep docs small / do not add specs". The allowlist is the set of
files that are *code inputs or hashed packet outputs*, not agent-facing instructions:
templates are hashed `sources` in source_manifest.json, scaffolds and RESULTS_INSERT are
hashed `outputs`. Anything else that appears as a narrative `.md` here fails the lint, and so
does exceeding `report.docs_budget_bytes` from configs/pipeline.json.

Usage:
    python lint_doc_budget.py [--root REPO]
Exit codes: 0 = inside budget, 1 = unexpected doc or over budget.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CC_REL = Path("src")
# No narrative docs are allowed inside the package.  The writing subsystem was removed
# (the manuscript is paused), so this is an empty allowlist rather than a budget of five
# files; any `src/**/*.md` that reappears is reported as unexpected.
ALLOWED: set[str] = set()
DEFAULT_BUDGET = 40000


def budget(root: Path) -> int:
    cfg_path = root / CC_REL / "configs" / "pipeline.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        return int(cfg.get("report", {}).get("docs_budget_bytes", DEFAULT_BUDGET))
    except (OSError, ValueError, TypeError):
        return DEFAULT_BUDGET


def audit(root: Path) -> dict:
    cc = root / CC_REL
    unexpected, seen = [], {}
    total = 0
    for path in sorted(cc.rglob("*.md")):
        rel = path.relative_to(cc).as_posix()
        if any(part in {"__pycache__", ".agents", "context_audit"} for part in path.parts):
            continue
        size = path.stat().st_size
        total += size
        seen[rel] = size
        if rel not in ALLOWED:
            unexpected.append(rel)
    limit = budget(root)
    return {
        "docs": seen,
        "unexpected": unexpected,
        "total_bytes": total,
        "budget_bytes": limit,
        "over_budget": total > limit,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[1]))
    args = parser.parse_args(argv)
    result = audit(Path(args.root).resolve())
    for rel, size in result["docs"].items():
        marker = "" if rel in ALLOWED else "  UNEXPECTED"
        print(f"{size:>7}  {rel}{marker}")
    print(f"{result['total_bytes']:>7}  total (budget {result['budget_bytes']})")
    if result["unexpected"]:
        print(f"FAIL: {len(result['unexpected'])} narrative doc(s) not in the allowlist; "
              f"move the content into config/tests or delete it", file=sys.stderr)
        return 1
    if result["over_budget"]:
        print(f"FAIL: doc budget exceeded by {result['total_bytes'] - result['budget_bytes']}B",
              file=sys.stderr)
        return 1
    print("OK: doc budget respected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
