"""Audit tầng waveform theo từng trục vật lý (pha 0 cải tổ, bước đo dữ liệu thô).

Không qua tokenizer/encoder nào: với mỗi file đo waveform nền trung vị
(pixel sound) và waveform đáp ứng defect trung bình (DR = defect − nền),
rồi trả lời bằng số:
- Hình thái nền giống/khác nhau thế nào khi chỉ đổi sensor, chỉ đổi waveform,
  chỉ đổi liftoff (cosine, đỉnh sóng, trọng tâm phổ)?
- Biên độ nền và đáp ứng defect suy giảm theo liftoff ra sao theo từng
  (sensor, waveform)?
- DR của defect giống nhau thế nào xuyên từng trục?

    python experiments/drivers/audit_waveform_cells.py [--specimens Corrosion Rivet_v1]
Output: experiments/rebuild/waveform_audit.json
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

from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402
from src.data.split import extract_file_metadata  # noqa: E402

GT_DIRS = {"Corrosion": "corrosion", "Rivet_v1": "rivet_v1", "Rivet_v2": "rivet_v2"}


def cos(a, b):
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d > 0 else float("nan")


def spectral_centroid(w):
    mag = np.abs(np.fft.rfft(w - w.mean()))
    if mag.sum() <= 0:
        return 0.0
    freqs = np.linspace(0, 1, len(mag))
    return float((freqs * mag).sum() / mag.sum())


def measure_file(path, gt):
    cscan = load_canonical_cscan_from_tdms(file_path=path, apply_transforms=True)
    sub = cscan[::3, ::3]
    g = gt[::3, ::3]
    sound = sub[g == 0]
    defect = sub[g == 1]
    bg_wave = np.median(sound, axis=0)
    dr_wave = defect.mean(0) - bg_wave if len(defect) else np.zeros_like(bg_wave)
    return {
        "bg_wave": bg_wave, "dr_wave": dr_wave,
        "bg_ptp": float(bg_wave.max() - bg_wave.min()),
        "bg_peak_idx": int(np.argmax(np.abs(bg_wave))),
        "bg_centroid": spectral_centroid(bg_wave),
        "dr_ptp": float(dr_wave.max() - dr_wave.min()),
        "dr_peak_idx": int(np.argmax(np.abs(dr_wave))) if len(defect) else -1,
        "cos_dr_bg": cos(dr_wave, bg_wave),
        "n_defect_sub": int(len(defect)),
    }


def main():
    ap = argparse.ArgumentParser(description="Waveform-level data audit per axis")
    ap.add_argument("--specimens", nargs="+", default=["Corrosion"])
    args = ap.parse_args()
    started = time.time()
    gt_by = {s: np.load(ROOT / "data" / "ground_truth" / GT_DIRS[s] / f"{GT_DIRS[s]}_gt_mask.npy")
             for s in GT_DIRS}
    files = sorted(glob.glob(str(ROOT / "data" / "**" / "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    chosen = [f for f in files if extract_file_metadata(f)["specimen"] in args.specimens]
    print(f"[audit] {len(chosen)} files", flush=True)

    rows = {}
    for i, p in enumerate(chosen, 1):
        meta = extract_file_metadata(p)
        m = measure_file(p, gt_by[meta["specimen"]])
        key = (meta["specimen"], meta["sensor"], meta["waveform"], meta["liftoff"])
        rows[key] = m
        print(f"[audit] {i}/{len(chosen)} {meta['specimen']}/{meta['sensor']}/{meta['waveform']}/{meta['liftoff']} "
              f"bg_ptp={m['bg_ptp']:.4f} peak={m['bg_peak_idx']} cent={m['bg_centroid']:.3f} "
              f"dr_ptp={m['dr_ptp']:.4f} dr_peak={m['dr_peak_idx']}", flush=True)

    def cell(spec, sensor, wave, lift):
        return rows.get((spec, sensor, wave, lift))

    result = {"specimens": args.specimens, "cells": {}, "comparisons": {}}
    for k, m in rows.items():
        result["cells"]["/".join(k)] = {kk: vv for kk, vv in m.items()
                                        if kk not in ("bg_wave", "dr_wave")}

    # Cosine nền/DR khi chỉ đổi đúng một trục (trung bình trên các cặp còn lại)
    axes = ("sensor", "waveform", "liftoff")
    for changed in axes:
        bg_sims, dr_sims, dr_aligned = [], [], []
        for k1, k2 in itertools.combinations(rows, 2):
            if k1[0] != k2[0]:
                continue
            diff = [a for a, x, y in zip(axes, k1[1:], k2[1:]) if x != y]
            if diff != [changed]:
                continue
            bg_sims.append(cos(rows[k1]["bg_wave"], rows[k2]["bg_wave"]))
            dr_sims.append(cos(rows[k1]["dr_wave"], rows[k2]["dr_wave"]))
        result["comparisons"][f"only_{changed}_differs"] = {
            "n_pairs": len(bg_sims),
            "bg_cosine_mean": float(np.mean(bg_sims)) if bg_sims else None,
            "bg_cosine_min": float(np.min(bg_sims)) if bg_sims else None,
            "dr_cosine_mean": float(np.mean(dr_sims)) if dr_sims else None,
            "dr_cosine_min": float(np.min(dr_sims)) if dr_sims else None,
        }

    # Suy giảm biên độ theo liftoff theo từng (specimen, sensor, waveform)
    att = {}
    for spec in args.specimens:
        for sensor in ("Hall_Air_Core", "Hall_Pot_Core", "TMR"):
            for wave in ("Square", "Gaussian", "Chirp"):
                z1, z2, z3 = cell(spec, sensor, wave, "z1"), cell(spec, sensor, wave, "z2"), cell(spec, sensor, wave, "z3")
                if z1 and z2 and z3 and z1["bg_ptp"] > 0:
                    att[f"{spec}/{sensor}/{wave}"] = {
                        "bg_ptp_z2_over_z1": z2["bg_ptp"] / z1["bg_ptp"],
                        "bg_ptp_z3_over_z1": z3["bg_ptp"] / z1["bg_ptp"],
                        "dr_ptp_z2_over_z1": z2["dr_ptp"] / max(z1["dr_ptp"], 1e-12),
                        "dr_ptp_z3_over_z1": z3["dr_ptp"] / max(z1["dr_ptp"], 1e-12),
                    }
    result["attenuation"] = att

    # Đỉnh sóng + trọng tâm phổ theo waveform (một sensor cố định để đối chứng)
    shape_by_wave = {}
    for wave in ("Square", "Gaussian", "Chirp"):
        peaks = [m["bg_peak_idx"] for (s, se, w, l), m in rows.items() if w == wave]
        cents = [m["bg_centroid"] for (s, se, w, l), m in rows.items() if w == wave]
        shape_by_wave[wave] = {"bg_peak_idx_mean": float(np.mean(peaks)),
                               "bg_peak_idx_std": float(np.std(peaks)),
                               "spectral_centroid_mean": float(np.mean(cents))}
    result["shape_by_waveform"] = shape_by_wave
    result["elapsed_sec"] = round(time.time() - started, 1)

    out = ROOT / "experiments" / "rebuild" / "waveform_audit.json"
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["comparisons"], indent=2, ensure_ascii=False))
    print(json.dumps(result["shape_by_waveform"], indent=2, ensure_ascii=False))
    print(f"[audit] attenuation sample: {dict(list(att.items())[:3])}")
    print(f"[audit] đã ghi {out} sau {result['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
