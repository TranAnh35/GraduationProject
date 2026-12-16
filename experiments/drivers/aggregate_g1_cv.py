"""Gộp kết quả G1 qua 8 fold LOCO thành một bảng CV duy nhất.

Đọc `g1_arms.json` (fold 0, đủ 9 run) và `g1_arms_fold1..7.json` (4 run then
chốt), gom per-file record theo run, bootstrap CI theo scan bằng
`src.evaluation.estimator.bootstrap_ci`, ghi `experiments/rebuild/G1_cv.md`.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.estimator import bootstrap_ci  # noqa: E402

OUT_DIR = ROOT / "experiments" / "rebuild"


def load_per_run(pattern: str = "g1_arms*.json") -> dict:
    files = sorted(OUT_DIR.glob(pattern))
    per_run: dict[str, list] = defaultdict(list)
    for fp in files:
        if not fp.is_file():
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        for label, run in data.get("runs", {}).items():
            per_run[label].extend(run.get("val_per_file", []))
    return per_run


def fmt(block) -> str:
    if block.get("mean") is None:
        return "—"
    if block.get("lo") is None:
        return f"{block['mean']:.3f}"
    return f"{block['mean']:.3f} [{block['lo']:.3f}, {block['hi']:.3f}]"


def paired(per_run, a: str, b: str):
    def by_scan(label):
        out: dict[str, list] = defaultdict(list)
        for r in per_run.get(label, []):
            out[r["scan_id"]].append(r["ap"])
        return out

    ka, kb = by_scan(a), by_scan(b)
    diffs = []
    for key in ka:
        if key in kb:
            for x, y in zip(ka[key], kb[key]):
                if x is not None and y is not None:
                    diffs.append(x - y)
    if not diffs:
        return {"n_pairs": 0, "mean_diff": None, "wins": 0}
    return {"n_pairs": len(diffs), "mean_diff": sum(diffs) / len(diffs),
            "wins": sum(1 for d in diffs if d > 0)}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Gộp G1 CV")
    ap.add_argument("--pattern", default="g1_arms*.json", help="glob file json trong experiments/rebuild")
    ap.add_argument("--out", default="G1_cv.md")
    args = ap.parse_args()
    per_run = load_per_run(args.pattern)
    rows = {}
    for label, recs in sorted(per_run.items()):
        rows[label] = {
            "n": len(recs),
            "ap": bootstrap_ci([r["ap"] for r in recs]),
            "ap_ratio": bootstrap_ci([r["ap_ratio"] for r in recs]),
            "auc": bootstrap_ci([r["auc"] for r in recs]),
            "pod": bootstrap_ci([r["pod"] for r in recs]),
        }

    lines = ["# G1 CV — 8 fold LOCO (val)", "",
             "Train 14 file / val 2 file mỗi fold; đủ 8 fold = 16 file val cho A0/A1/A2/A1_const.",
             "A3/A4/C-shuf chỉ có fold 0 (xem G1.md). CI bootstrap theo scan.", "",
             "| Run | n file | AP [95% CI] | AP/chance | AUC | POD |",
             "|---|---:|---:|---:|---:|---:|"]
    for label in sorted(rows):
        r = rows[label]
        lines.append(f"| {label} | {r['n']} | {fmt(r['ap'])} | {fmt(r['ap_ratio'])} | "
                     f"{fmt(r['auc'])} | {fmt(r['pod'])} |")
    lines.append("")
    lines.append("## So sánh ghép cặp theo từng file val (AP)")
    lines.append("")
    lines.append("| Cặp | n cặp | ΔAP trung bình | Thắng |")
    lines.append("|---|---:|---:|---:|")
    pairs = {}
    for a, b in (("A1", "A1_const"), ("A0", "A1_const"), ("A2", "A1_const"), ("A0", "A1"), ("A2", "A1")):
        p = paired(per_run, a, b)
        pairs[f"{a} vs {b}"] = p
        md = "—" if p["mean_diff"] is None else f"{p['mean_diff']:+.4f}"
        lines.append(f"| {a} − {b} | {p['n_pairs']} | {md} | {p['wins']}/{p['n_pairs']} |")
    lines.append("")
    path = OUT_DIR / args.out
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
