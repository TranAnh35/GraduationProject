"""Allowed-pair census + defect-label floor audit (metadata + GT masks only).

Part 1 — pair census: enumerate the 81-file 3x3x3x3 factorial (liftoff x
waveform x sensor x specimen) from filenames and count directed pairs under
the Lean `AllowedPair` rule (Foundation.lean: change 1-3 factors, at least one
anchor), broken down by Hamming distance and by which factor anchors. Mirrors
the Lean constants allowedPairsTotal / specimenAnchoredPairsTotal /
conditionAnchoredPairsTotal.

Part 2 — defect-label floor: for specimen-changing pairs, the target scan's
defect map is not determined by the context scan. At dataset coordinates
(grid_stride=4 over the canonical 270 px side) measure the fraction of pixels
where the two specimens' defect presence (GT mask == 1) disagrees — the
irreducible label-inconsistent fraction of cross-specimen pair samples,
analogous to `specimen_changing_floor` / `cross_specimen_floor`.

Usage: python experiments/drivers/run_allowed_pair_audit.py
Output: experiments/restart/allowed_pair_audit.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from src.data.split import extract_file_metadata  # noqa: E402

MASKS = {
    "Corrosion": REPO / "data/ground_truth/corrosion/corrosion_gt_mask.npy",
    "Rivet_v1": REPO / "data/ground_truth/rivet_v1/rivet_v1_gt_mask.npy",
    "Rivet_v2": REPO / "data/ground_truth/rivet_v2/rivet_v2_gt_mask.npy",
}
SPECIMENS = ["Corrosion", "Rivet_v1", "Rivet_v2"]
GRID_STRIDE = 4
SIDE = 270


def pair_census():
    files = sorted(
        p for p in (REPO / "data").rglob("*.tdms") if not p.name.endswith("_index.tdms")
    )
    cells = {}
    for f in files:
        m = extract_file_metadata(str(f))
        cell = (m["liftoff"], m["waveform"], m["sensor"], m["specimen"])
        cells[cell] = str(f)
    assert len(cells) == 81, f"expected 81 factorial cells, got {len(cells)}"

    by_hamming = Counter()
    by_anchor = Counter()
    specimen_changing = 0
    for f in cells:
        for g in cells:
            if f == g:
                continue
            diff = [i for i in range(4) if f[i] != g[i]]
            if len(diff) == 4:
                continue  # no anchor: excluded by AllowedPair
            k = len(diff)
            by_hamming[k] += 1
            anchored = [i for i in range(4) if f[i] == g[i]]
            key = "specimen" if 3 in anchored else "+".join(
                ["liftoff", "waveform", "sensor"][i] for i in anchored
            )
            by_anchor[key] += 1
            if f[3] != g[3]:
                specimen_changing += 1

    return {
        "n_cells": len(cells),
        "allowed_pairs": sum(by_hamming.values()),
        "by_hamming_distance": {f"k{k}": v for k, v in sorted(by_hamming.items())},
        "by_anchor_factor": dict(sorted(by_anchor.items())),
        "specimen_changing_pairs": specimen_changing,
        "specimen_changing_share": specimen_changing / sum(by_hamming.values()),
        "growth_vs_specimen_anchored": sum(by_hamming.values()) / by_anchor["specimen"],
    }


def defect_label_floor():
    from scipy.ndimage import binary_dilation

    raw = {p: (np.load(MASKS[p]) == 1) for p in SPECIMENS}
    for p, m in raw.items():
        assert m.shape == (SIDE, SIDE), (p, m.shape)
    # A defect influences every patch whose 25-probe star (outer radius ~7-8 px)
    # reaches it, so dilate the GT mask by the patch footprint before scoring
    # coordinate disagreement. Report several radii to show sensitivity.
    radii = [0, 4, 8, 12, 16]
    masks = {
        r: {p: binary_dilation(raw[p], iterations=r) if r else raw[p] for p in SPECIMENS}
        for r in radii
    }
    coords = np.s_[0:SIDE:GRID_STRIDE, 0:SIDE:GRID_STRIDE]
    out = {"dilation_px": {}}
    for r in radii:
        per_pair = {}
        for i, p1 in enumerate(SPECIMENS):
            for p2 in SPECIMENS[i + 1 :]:
                a = masks[r][p1][coords]
                b = masks[r][p2][coords]
                per_pair[f"{p1}->{p2}"] = {
                    "coord_disagreement": float(np.mean(a != b)),
                    "coord_defect_union": float(np.mean(a | b)),
                }
        out["dilation_px"][str(r)] = per_pair
    out["note"] = (
        "coord_disagreement = fraction of dataset coordinates where dilated "
        "defect presence differs between the two specimens; for a "
        "specimen-changing pair the target defect signal at those coords is "
        "absent from the context (specimen_changing_floor). Same-specimen "
        "pairs have coord_disagreement = 0 by construction. The fraction is "
        "per-coordinate; the loss-weighted floor is larger because defect "
        "coordinates carry much bigger latent deviations than background."
    )
    return out


def main():
    out = {"pair_census": pair_census(), "defect_label_floor": defect_label_floor()}
    out_path = REPO / "experiments/restart/allowed_pair_audit.json"
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
