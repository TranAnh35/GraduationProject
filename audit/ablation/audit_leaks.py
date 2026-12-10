"""Existence-based leak audit for the T2 replicates.

The `## Files opened` section is self-reported, so it can be wrong in two directions. This
script does not trust the labels; it resolves every claimed path against the replica:

  EXISTS   the file is present in that replica -> reading it was legitimate in any condition
  MISSING  the path does not exist in that replica -> the agent either hallucinated the read
           or reached outside the replica; both invalidate the replicate's isolation claim
  OUTSIDE  the path is absolute or `..`-relative -> outside the worktree

It also answers the question the audit exists for: for each condition, which documentation
files were present, which were actually opened, and which were never opened.

Usage: python audit_leaks.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
WT = REPO / ".kilo" / "worktrees"
REL = Path("src/ABLATION_ANSWER.md")
PATH_RE = re.compile(r"^[\w./\\-]+\.(md|csv|json|py|npy|bib|svg|png|ipynb|ps1|txt)$", re.I)


def opened_files(text: str) -> list[str]:
    parts = re.split(r"(?im)^##\s+Files opened\b", text)
    if len(parts) < 2:
        return []
    out = []
    for line in parts[1].splitlines():
        s = line.strip().lstrip("-*+ \t").strip().strip("`").strip()
        s = re.sub(r"`.*$", "", s).strip()  # drop trailing prose after a backticked path
        s = s.split(" (")[0].strip().strip("`")
        if PATH_RE.match(s):
            out.append(s)
    return out


def docs_in_replica(wt: Path) -> set[str]:
    """Every narrative doc that exists in this replica, repo-relative with forward slashes."""
    cc = wt / "src"
    docs = set()
    for p in cc.rglob("*.md"):
        docs.add(p.relative_to(wt).as_posix())
    return docs


def main() -> int:
    seal = json.loads((ROOT / "seal.json").read_text(encoding="utf-8"))
    sealed = json.loads((ROOT / "sealed_map.json").read_text(encoding="utf-8"))
    inverted = {v["run"]: (sample, v["condition"]) for sample, v in sealed.items()}

    report = {}
    per_cond = {}
    for run, meta in seal["runs"].items():
        sample, cond = inverted[run]
        wt = WT / run
        raw = (wt / REL).read_text(encoding="utf-8", errors="replace")
        claimed = opened_files(raw)
        present = docs_in_replica(wt)

        status, outside, missing = {}, [], []
        for p in claimed:
            norm = p.replace("\\", "/")
            if re.match(r"^[A-Za-z]:", norm) or norm.startswith(".."):
                outside.append(p)
                continue
            hit = "EXISTS" if (wt / norm).is_file() else "MISSING"
            status[p] = hit
            if hit == "MISSING":
                missing.append(p)

        opened_docs = {p.replace("\\", "/") for p, s in status.items() if s == "EXISTS"}
        docs_opened = sorted(present & opened_docs)
        never = sorted(present - opened_docs)
        report[sample] = {
            "condition": cond,
            "claimed_files": len(claimed),
            "exists": sum(1 for s in status.values() if s == "EXISTS"),
            "missing": missing,
            "outside_worktree": outside,
            "docs_present": len(present),
            "docs_opened": docs_opened,
            "docs_never_opened": never,
            "isolation_ok": not outside and not missing,
        }
        per_cond.setdefault(cond, []).append(sample)

    (ROOT / "leak_audit_T2.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    for cond in "ABC":
        samples = per_cond.get(cond, [])
        print(f"\n== condition {cond} ({len(samples)} replicates) ==")
        for s in samples:
            r = report[s]
            print(f"  {s}: claimed={r['claimed_files']} exists={r['exists']} "
                  f"missing={len(r['missing'])} outside={len(r['outside_worktree'])} "
                  f"docs {len(r['docs_opened'])}/{r['docs_present']} opened  ok={r['isolation_ok']}")
        never = sorted({d for s in samples for d in report[s]["docs_never_opened"]})
        if never:
            print(f"  never opened by any replicate: {len(never)} files")
            for d in never:
                print(f"    - {d}")
    bad = [s for s, r in report.items() if not r["isolation_ok"]]
    print("\nisolation failures:", bad or "none")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
