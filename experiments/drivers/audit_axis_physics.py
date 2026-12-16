"""Pha 0 cải tổ, bước đo vật lý theo từng trục (không qua encoder/tokenizer).

Trả lời bằng số:
1. TMR có phải waveform của Hall bị lật trục thời gian không?
   (cosine nền/DR gốc vs đã đảo ngược vs lệch pha tối ưu, theo từng cặp sensor)
2. Footprint không gian của đáp ứng defect rộng/hẹp thế nào theo sensor?
   (hồ sơ năng lượng phần dư theo khoảng cách tới defect)
3. Bản đồ phần dư ở cùng toạ độ có tương quan xuyên condition không,
   khi chỉ đổi đúng một trục (sensor / waveform / liftoff)?

    python experiments/drivers/audit_axis_physics.py
Output: experiments/rebuild/axis_physics_audit.json
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from scipy import ndimage as ndi  # noqa: E402

from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402
from src.data.split import extract_file_metadata  # noqa: E402

GT_DIRS = {"Corrosion": "corrosion", "Rivet_v1": "rivet_v1", "Rivet_v2": "rivet_v2"}


def cos(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else float("nan")


def best_lag_cos(a, b, max_lag=32):
    a = a - a.mean(); b = b - b.mean()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return float("nan"), 0
    best, best_lag = -2.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag < 0:
            x, y = a[:lag], b[-lag:]
        elif lag > 0:
            x, y = a[lag:], b[:-lag]
        else:
            x, y = a, b
        if len(x) < 16:
            continue
        v = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))
        if v > best:
            best, best_lag = v, lag
    return best, best_lag


def measure(path, gt):
    cscan = load_canonical_cscan_from_tdms(file_path=path, apply_transforms=True)
    sub = cscan[::3, ::3]
    g = gt[::3, ::3]
    bg_wave = np.median(sub[g == 0], axis=0)
    dr_wave = sub[g == 1].mean(0) - bg_wave if np.any(g == 1) else np.zeros_like(bg_wave)
    resid = np.sqrt(np.mean((cscan - bg_wave) ** 2, axis=-1))  # [H,W] full-res
    return bg_wave, dr_wave, resid.astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description="Physics audit per axis")
    ap.add_argument("--specimens", nargs="+", default=["Corrosion", "Rivet_v1"])
    args = ap.parse_args()
    started = time.time()
    gt_by = {s: np.load(ROOT / "data" / "ground_truth" / GT_DIRS[s] / f"{GT_DIRS[s]}_gt_mask.npy")
             for s in GT_DIRS}
    files = sorted(glob.glob(str(ROOT / "data" / "**" / "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    chosen = [f for f in files if extract_file_metadata(f)["specimen"] in args.specimens]
    print(f"[ax] {len(chosen)} files", flush=True)

    data = {}  # key -> dict(bg, dr, resid)
    for i, p in enumerate(chosen, 1):
        meta = extract_file_metadata(p)
        bg, dr, resid = measure(p, gt_by[meta["specimen"]])
        data[(meta["specimen"], meta["sensor"], meta["waveform"], meta["liftoff"])] = {
            "bg": bg, "dr": dr, "resid": resid, "path": p,
        }
        if i % 10 == 0:
            print(f"[ax] {i}/{len(chosen)}", flush=True)

    axes = ("sensor", "waveform", "liftoff")
    out = {"specimens": args.specimens, "sensor_pair_alignment": {}, "axis_similarity": {},
           "resid_map_correlation": {}, "footprint": {}}

    # 1. Sensor pairs: gốc vs đảo thời gian vs lệch pha tối ưu (nền + DR)
    sensors = ("Hall_Air_Core", "Hall_Pot_Core", "TMR")
    for sa, sb in itertools.combinations(sensors, 2):
        rec = {"bg": [], "bg_rev": [], "bg_lag": [], "dr": [], "dr_rev": [], "dr_lag": []}
        for (spec, se, w, l), v in data.items():
            if se != sa:
                continue
            other = data.get((spec, sb, w, l))
            if other is None:
                continue
            rec["bg"].append(cos(v["bg"], other["bg"]))
            rec["bg_rev"].append(cos(v["bg"], other["bg"][::-1]))
            rec["bg_lag"].append(best_lag_cos(v["bg"], other["bg"])[0])
            rec["dr"].append(cos(v["dr"], other["dr"]))
            rec["dr_rev"].append(cos(v["dr"], other["dr"][::-1]))
            rec["dr_lag"].append(best_lag_cos(v["dr"], other["dr"])[0])
        out["sensor_pair_alignment"][f"{sa} vs {sb}"] = {
            k: (float(np.mean(v)) if v else None) for k, v in rec.items()
        } | {"n": len(rec["bg"])}

    # 2. Similarity khi chỉ đổi đúng một trục (nền + DR, gốc và lệch pha)
    for changed in axes:
        rec = {"bg": [], "dr": [], "dr_lag": []}
        for k1, k2 in itertools.combinations(data, 2):
            if k1[0] != k2[0]:
                continue
            diff = [a for a, x, y in zip(axes, k1[1:], k2[1:]) if x != y]
            if diff != [changed]:
                continue
            rec["bg"].append(cos(data[k1]["bg"], data[k2]["bg"]))
            rec["dr"].append(cos(data[k1]["dr"], data[k2]["dr"]))
            rec["dr_lag"].append(best_lag_cos(data[k1]["dr"], data[k2]["dr"])[0])
        out["axis_similarity"][changed] = {
            "n_pairs": len(rec["bg"]),
            "bg_cos_mean": float(np.mean(rec["bg"])) if rec["bg"] else None,
            "dr_cos_mean": float(np.mean(rec["dr"])) if rec["dr"] else None,
            "dr_cos_lagadj_mean": float(np.mean(rec["dr_lag"])) if rec["dr_lag"] else None,
        }

    # 3. Tương quan bản đồ phần dư cùng toạ độ khi chỉ đổi một trục (toàn ảnh + vùng gần defect)
    for changed in axes:
        full, near = [], []
        for k1, k2 in itertools.combinations(data, 2):
            if k1[0] != k2[0]:
                continue
            diff = [a for a, x, y in zip(axes, k1[1:], k2[1:]) if x != y]
            if diff != [changed]:
                continue
            ra = data[k1]["resid"].ravel(); rb = data[k2]["resid"].ravel()
            full.append(float(np.corrcoef(ra, rb)[0, 1]))
            gt = gt_by[k1[0]]
            near_mask = ndi.distance_transform_edt(gt == 0) <= 15
            near.append(float(np.corrcoef(data[k1]["resid"][near_mask], data[k2]["resid"][near_mask])[0, 1]))
        out["resid_map_correlation"][changed] = {
            "n_pairs": len(full),
            "full_mean": float(np.mean(full)) if full else None,
            "near_defect_mean": float(np.mean(near)) if near else None,
        }

    # 4. Footprint: năng lượng phần dư theo khoảng cách tới defect, theo sensor
    maxd = 30
    for sensor in sensors:
        sums = np.zeros(maxd + 1); counts = np.zeros(maxd + 1)
        for (spec, se, w, l), v in data.items():
            if se != sensor:
                continue
            gt = gt_by[spec]
            dist_out = ndi.distance_transform_edt(gt == 0)  # 0 trong defect, tăng ra ngoài
            dist_in = ndi.distance_transform_edt(gt == 1)
            signed = np.where(gt == 1, -dist_in, dist_out).astype(int)  # âm = trong defect
            for d in range(maxd + 1):
                m = signed == d
                if np.any(m):
                    sums[d] += float(v["resid"][m].sum()); counts[d] += int(m.sum())
        prof = sums / np.maximum(counts, 1)
        inside = []
        for d in range(1, 11):
            vals = []
            for (spec, se, w, l), v in data.items():
                if se != sensor:
                    continue
                gt = gt_by[spec]
                dist_in = ndi.distance_transform_edt(gt == 1)
                m = (gt == 1) & (dist_in == d)
                if np.any(m):
                    vals.append(float(v["resid"][m].mean()))
            inside.append(float(np.mean(vals)) if vals else None)
        peak = float(np.nanmax([x if x is not None else np.nan for x in inside])) if inside else 0.0
        half = next((d for d in range(maxd + 1) if prof[d] <= 0.05 + 0.5 * (peak - 0.05)), None) \
            if peak > 0.05 else None
        out["footprint"][sensor] = {
            "outside_profile_by_px": [round(float(x), 5) for x in prof[:16]],
            "inside_by_depth_px": inside,
            "approx_half_decay_px_outside": half,
        }

    out["elapsed_sec"] = round(time.time() - started, 1)
    path = ROOT / "experiments" / "rebuild" / "axis_physics_audit.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["sensor_pair_alignment"], indent=2, ensure_ascii=False))
    print(json.dumps(out["axis_similarity"], indent=2, ensure_ascii=False))
    print(json.dumps(out["resid_map_correlation"], indent=2, ensure_ascii=False))
    for s, f in out["footprint"].items():
        print(s, "half_decay_px=", f["approx_half_decay_px_outside"],
              "outside[:8]=", [round(x, 4) for x in f["outside_profile_by_px"][:8]])
    print(f"[ax] đã ghi {path} sau {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
