"""Mechanical enforcement for the doc-link rule that used to live in README.md prose.

Finds Markdown inline links with relative targets and fails when the target file
does not exist. Absolute URLs, mailto, anchors-only and template placeholders are
ignored. Runs CPU-only with the stdlib.

Usage:
    python lint_doc_links.py [FILE ...]      # default: repo agent-facing docs
Exit codes: 0 = all links resolve, 1 = dangling links found.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

# Matches [label](target) but not images ![label](target).
LINK_RE = re.compile(r"(?<!!)\[[^\]\n]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
SKIP_PREFIXES = ("http://", "https://", "mailto:", "#", "data:", "tel:")

DEFAULT_DOCS = [
    "AGENTS.md",
    "PLAN.md",
    "docs/DESIGN.md",
    "docs/PROTOCOL.md",
    "docs/JOURNAL.md",
]


def find_dangling_links(paths, repo_root):
    """Return [(doc, target, resolved_path)] for every broken relative link."""
    broken = []
    for raw in paths:
        doc = Path(raw)
        if not doc.is_absolute():
            doc = repo_root / doc
        if not doc.is_file():
            continue
        text = doc.read_text(encoding="utf-8", errors="replace")
        for match in LINK_RE.finditer(text):
            target = match.group(1).strip("<>")
            if target.startswith(SKIP_PREFIXES) or not target:
                continue
            target_path = target.split("#", 1)[0]
            if not target_path:
                continue
            resolved = (doc.parent / target_path).resolve()
            if not resolved.exists():
                broken.append((str(doc.relative_to(repo_root)).replace("\\", "/"), target, str(resolved)))
    return broken


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="Markdown files to check")
    parser.add_argument("--repo-root", default=os.getcwd())
    args = parser.parse_args(argv)
    root = Path(args.repo_root).resolve()
    paths = args.paths or DEFAULT_DOCS
    missing = [p for p in paths if not (root / p).is_file()]
    if missing:
        # A default doc that cannot be found would make this lint silently vacuous.
        for p in missing:
            print(f"MISSING doc: {p} (repo-root={root})")
        return 1
    broken = find_dangling_links(paths, root)
    if broken:
        for doc, target, resolved in broken:
            print(f"DANGLING {doc}: '{target}' -> {resolved}")
        return 1
    print(f"OK: {len(paths)} doc(s), all relative links resolve")
    return 0


if __name__ == "__main__":
    sys.exit(main())
