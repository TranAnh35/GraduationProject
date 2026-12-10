"""Collect T2 probe scores, blind artifacts and audit leaks in one pass (sequential runs).

Reads only replica artifacts plus seal.json. Prints NO condition label: the run->condition
mapping stays sealed in `sealed_map.json` until `score_T2.py` runs after judging.

Usage: python process_T2.py
"""
from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
WT = REPO / ".kilo" / "worktrees"
REL = Path("src/ABLATION_ANSWER.md")
OUT = ROOT / "blinded3"
sys.path.insert(0, str(ROOT))
from probe_T2 import score  # noqa: E402


def scrub(text: str) -> str:
    """Strip anything that could identify the condition or the run."""
    text = re.split(r"(?im)^##\s*Files opened\b", text)[0]
    text = re.sub(r"(?i)run3-0\d", "[RUN]", text)
    text = re.sub(r"(?i)\bcondition\s*[abc]\b|\bcond=[abc]\b", "[CONDITION]", text)
    text = re.sub(r"(?i)\bctx3-[abc]\b|ABLATION_CONDITION", "[CONDITION]", text)
    text = re.sub(r"[A-Za-z]:\\[^`\s)\]]*run3-0\d", "[WORKTREE]", text)
    text = re.sub(r"\b[0-9a-f]{7,40}\b", "[HASH]", text)
    return text.strip() + "\n"


def opened_files(text: str) -> list[str]:
    parts = re.split(r"(?im)^##\s+Files opened\b", text)
    if len(parts) < 2:
        return []
    out = []
    for line in parts[1].splitlines():
        s = line.strip().lstrip("-*+ \t").strip("`").strip()
        if s:
            out.append(s)
    return out


def main() -> int:
    seal = json.loads((ROOT / "seal.json").read_text(encoding="utf-8"))
    runs = list(seal["runs"].keys())
    rng = random.Random(seal["seed"] + 1)
    order = runs[:]
    rng.shuffle(order)

    OUT.mkdir(parents=True, exist_ok=True)
    probes, leaks, sealed = {}, {}, {}
    missing = []

    for idx, run in enumerate(order, start=1):
        sample = f"sample3-{idx:02d}"
        path = WT / run / REL
        if not path.is_file():
            missing.append(run)
            print(f"{sample} MISSING artifact")
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        r = score(raw)
        probes[sample] = {k: r[k] for k in ("R1", "R2", "R3", "R4", "R5", "total")}
        probes[sample]["detail"] = r["detail"]
        (OUT / f"{sample}.md").write_text(scrub(raw), encoding="utf-8")

        opened = opened_files(raw)
        blob = " ".join(opened).lower()
        flags = []
        if "writing/specs" in blob or "writing\\specs" in blob:
            flags.append("specs opened")
        if re.search(r"(^|[\\/`\s])readme\.md", blob):
            flags.append("README opened")
        if "context_audit" in blob or "rubric" in blob or "preregistration" in blob:
            flags.append("eval metadata opened")
        if re.search(r"run3-0\d", blob):
            flags.append("named another replica")
        leaks[sample] = {"files_opened": opened, "leaks": flags}
        sealed[sample] = {"run": run, "condition": seal["runs"][run]["condition"]}
        print(f"{sample} probe={r['total']} opened={len(opened)} leaks={len(flags)}")

    (ROOT / "probe_T2_scores.json").write_text(json.dumps(probes, indent=2), encoding="utf-8")
    (ROOT / "leak_audit_T2.json").write_text(json.dumps(leaks, indent=2, ensure_ascii=False), encoding="utf-8")
    (ROOT / "sealed_map.json").write_text(json.dumps(sealed, indent=2), encoding="utf-8")
    print(f"written probe_T2_scores.json, leak_audit_T2.json, sealed_map.json, {OUT.name}/")
    if missing:
        print("MISSING:", ", ".join(missing))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
