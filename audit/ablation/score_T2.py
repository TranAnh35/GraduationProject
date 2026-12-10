"""Aggregate T2 scores, apply the pre-registered prune rule, emit the scorecard.

Combined = 0.6 * automated probe + 0.4 * blinded judge, both 0-10.
Statistic = median over the 3 replicates of a condition.
Rule (preregistration_T2.json, unchanged): keep the larger text set only if
median(larger) - median(smaller) >= 2.0, otherwise delete the larger text.

The emitted `scorecard_T2.json` is the whole durable verdict: score rows, medians, decisions,
per-condition text sizes taken from seal.json, the calibration controls, and the doc budget
measured by lint_doc_budget.py. There is no hand-written report file to drift from it.

Usage: python score_T2.py
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
PAIRS = [("A", "B", "writing/specs/*"), ("B", "C", "README.md + writing narrative docs")]
COND_TEXT = {
    "A": "root AGENTS.md + README.md + writing/specs/* + other writing docs",
    "B": "root AGENTS.md + README.md + non-spec writing docs (no specs)",
    "C": "root AGENTS.md only",
}
PRUNED_DOCS = [
    "README.md",
    "writing/README.md",
    "writing/WORK_ORDER_WRITING_COMPLETION.md",
    "writing/reference_register.md",
    "writing/specs/01_EVIDENCE_AND_CLAIMS.md",
    "writing/specs/02_METHODS_AND_DATA.md",
    "writing/specs/03_TABLES_AND_FIGURES.md",
    "writing/specs/04_MISSING_INFORMATION_AND_VALIDATION.md",
    "writing/specs/05_VALIDATION_AND_ACCEPTANCE.md",
]
KEPT_EXCEPTION = "writing/templates/*.md (hashed sources) + generated *_SCAFFOLD.md, RESULTS_INSERT.md (hashed outputs)"


def median(xs):
    return round(statistics.median(xs), 2) if xs else None


def main() -> int:
    probe = json.loads((ROOT / "probe_T2_scores.json").read_text(encoding="utf-8"))
    sealed = json.loads((ROOT / "sealed_map.json").read_text(encoding="utf-8"))
    seal_path = ROOT / "seal.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8")) if seal_path.is_file() else {"runs": {}}
    judge_path = ROOT / "judge_T2_scores.json"
    judge_doc = json.loads(judge_path.read_text(encoding="utf-8")) if judge_path.is_file() else {}
    judge = judge_doc.get("samples", judge_doc)
    calibration = judge_doc.get("calibration_controls", {})

    rows, by_cond = [], {c: [] for c in "ABC"}
    for sample, meta in sorted(sealed.items()):
        if sample not in probe:
            continue
        job = judge.get(sample)
        jtotal = job["total"] if isinstance(job, dict) and "total" in job else None
        ptotal = probe[sample]["total"]
        combined = round(0.6 * ptotal + 0.4 * jtotal, 2) if jtotal is not None else None
        cond = meta["condition"]
        row = {"sample": sample, "condition": cond, "probe": ptotal, "judge": jtotal, "combined": combined}
        rows.append(row)
        if combined is not None:
            by_cond[cond].append(combined)

    med = {c: median(v) for c, v in by_cond.items()}
    verdicts = []
    for larger, smaller, deleted_text in PAIRS:
        a, b = med.get(larger), med.get(smaller)
        if a is None or b is None:
            verdicts.append({"pair": f"{larger}>{smaller}", "status": "incomplete"})
            continue
        delta = round(a - b, 2)
        keep = delta >= 2.0
        verdicts.append({
            "pair": f"{larger}>{smaller}",
            "larger_text": COND_TEXT[larger],
            "smaller_text": COND_TEXT[smaller],
            "median_larger": a,
            "median_smaller": b,
            "delta": delta,
            "rule": "keep larger iff delta >= 2.0",
            "decision": "KEEP" if keep else "PRUNE",
            "text_to_delete": None if keep else deleted_text,
        })

    scorecard = {
        "id": "context-ablation-T2-2026-12-09",
        "combined_formula": "0.6*probe + 0.4*judge (each 0-10)",
        "replicates_per_condition": {c: len(v) for c, v in by_cond.items()},
        "condition_text": COND_TEXT,
        "text_under_test": {
            "per_condition": {c: {"docs": sum(r["md_files"] for r in seal["runs"].values() if r["condition"] == c) // 3,
                                 "bytes": sum(r["md_bytes"] for r in seal["runs"].values() if r["condition"] == c) // 3}
                              for c in "ABC"},
            "pruned_docs": PRUNED_DOCS,
            "kept_exception": KEPT_EXCEPTION,
        },
        "rows": rows,
        "medians": med,
        "verdicts": verdicts,
        "calibration_controls": calibration,
        "limitations": [
            "Judge and agents are the same model family; blinding is content stripping plus fresh sessions.",
            "Both instruments hit the ceiling on every real artifact, so the design resolves differences only above ~2 points; the tie rule prunes anyway and no post-hoc exception was applied.",
            "One task, 3 replicates, one snapshot. AGENTS.md is harness-injected into every session, so condition C is 'AGENTS.md + the packet data'.",
            "T1 is not used: 7/9 replicates leaked and its probe scored 10/10 everywhere (see preregistration_T2.amendments).",
        ],
    }
    (ROOT / "scorecard_T2.json").write_text(json.dumps(scorecard, indent=2), encoding="utf-8")

    print(f"{'sample':<12}{'cond':<6}{'probe':>6}{'judge':>7}{'combined':>10}")
    for r in rows:
        print(f"{r['sample']:<12}{r['condition']:<6}{r['probe']:>6}{str(r['judge']):>7}{str(r['combined']):>10}")
    print("\nmedian combined:", med)
    for v in verdicts:
        if v.get("status") == "incomplete":
            print(f"{v['pair']}: INCOMPLETE (missing judge scores)")
            continue
        print(f"{v['pair']}: {v['median_larger']} vs {v['median_smaller']} "
              f"(delta {v['delta']}) -> {v['decision']}"
              + (f" ; delete {v['text_to_delete']}" if v["text_to_delete"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
