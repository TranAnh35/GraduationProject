"""Diagnostic D1: interaction magnitude of the defect response by Hamming distance.

For every canonical scan, the defect response vector is
    DR(scan) = mean waveform over GT defect pixels
               - median waveform over sampled background pixels   (128 samples)
Relative to a fixed reference condition per specimen
(Hall_Air_Core x Square x z1), this script measures:
  * ||DR(c) - DR(ref)|| / ||DR(ref)|| and cos(DR(c), DR(ref)) grouped by
    Hamming distance (0..3) and by which axes changed;
  * the additive (main-effects) vs interaction share of DR variation over
    the 3x3x3 condition factorial, per specimen and pooled;
  * same-condition cross-specimen DR distances vs same-specimen
    cross-condition (Hamming-3) DR distances -- whether condition drift at
    the signal level exceeds specimen separation.

Output: proofs/diagnose_interaction.json (+ DR matrix in the same file, rounded).
This is a measurement only: no model is trained and no objective is changed.
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402

SENSORS = ["Hall_Air_Core", "Hall_Pot_Core", "TMR"]
SPECIMENS = ["Corrosion", "Rivet_v1", "Rivet_v2"]
WAVEFORMS = ["Square", "Gauss", "Chirp"]
LIFTOFFS = ["z1", "z2", "z3"]
REF = ("Hall_Air_Core", "Square", "z1")

MASKS = {
    "Corrosion": REPO / "data/ground_truth/corrosion/corrosion_gt_mask.npy",
    "Rivet_v1": REPO / "data/ground_truth/rivet_v1/rivet_v1_gt_mask.npy",
    "Rivet_v2": REPO / "data/ground_truth/rivet_v2/rivet_v2_gt_mask.npy",
}


def meta_of(path: Path):
    parts = path.parts
    sensor = next(s for s in SENSORS if s in parts)
    specimen = next(s for s in SPECIMENS if s in parts)
    waveform = next(w for w in WAVEFORMS if w in parts)
    liftoff = next(z for z in LIFTOFFS if ("_" + z + "_") in path.name)
    return sensor, specimen, waveform, liftoff


def main():
    files = sorted(f for f in (REPO / "data").rglob("*.tdms") if any(s in f.parts for s in SENSORS))
    rng = np.random.RandomState(0)
    DR = {}
    rows = []
    for k, f in enumerate(files):
        sensor, specimen, waveform, liftoff = meta_of(f)
        cs = load_canonical_cscan_from_tdms(str(f))
        mask = np.load(MASKS[specimen])
        d_idx = np.argwhere(mask == 1)
        b_idx = np.argwhere(mask == 0)
        dw = cs[d_idx[:, 0], d_idx[:, 1]]
        b_sel = b_idx[rng.choice(len(b_idx), size=5000, replace=False)]
        bw = cs[b_sel[:, 0], b_sel[:, 1]]
        dr = dw.mean(axis=0) - np.median(bw, axis=0)
        key = (sensor, specimen, waveform, liftoff)
        DR[key] = dr
        rows.append(
            dict(
                sensor=sensor, specimen=specimen, waveform=waveform, liftoff=liftoff,
                dr_norm=float(np.linalg.norm(dr)),
                defect_ptp_mean=float(np.median(dw.max(axis=1) - dw.min(axis=1))),
                bg_ptp_median=float(np.median(bw.max(axis=1) - bw.min(axis=1))),
            )
        )
        del cs, dw, bw
        if (k + 1) % 10 == 0:
            print(f"{k + 1}/{len(files)}", flush=True)

    def hamming(a, b):
        return sum(x != y for x, y in zip(a, b))

    def aligned_cos(a, b):
        # max cosine over circular shifts of a (time-alignment-invariant shape persistence)
        fa = np.fft.rfft(a)
        fb = np.fft.rfft(b)
        corr = np.fft.irfft(fa * np.conj(fb), n=len(a))
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
        return float(np.max(np.abs(corr)) / denom), int(np.argmax(np.abs(corr)))

    def mag_dist(a, b):
        ma = np.abs(np.fft.rfft(a))
        mb = np.abs(np.fft.rfft(b))
        ma = ma / (np.linalg.norm(ma) + 1e-12)
        mb = mb / (np.linalg.norm(mb) + 1e-12)
        return float(np.linalg.norm(ma - mb))

    # --- drift vs reference condition, grouped by Hamming and changed axes
    drift = []
    for r in rows:
        cond = (r["sensor"], r["waveform"], r["liftoff"])
        ref = DR[(REF[0], r["specimen"], REF[1], REF[2])]
        dr = DR[(r["sensor"], r["specimen"], r["waveform"], r["liftoff"])]
        changed = tuple(n for n, x, y in zip(["sensor", "waveform", "liftoff"], cond, REF) if x != y)
        ac, lag = aligned_cos(dr, ref)
        drift.append(
            dict(
                specimen=r["specimen"], hamming=hamming(cond, REF), changed="+".join(changed) or "none",
                rel_dist=float(np.linalg.norm(dr - ref) / (np.linalg.norm(ref) + 1e-12)),
                cos=float(np.dot(dr, ref) / ((np.linalg.norm(dr) * np.linalg.norm(ref)) + 1e-12)),
                cos_aligned=ac, best_lag=lag, mag_dist=mag_dist(dr, ref),
            )
        )
    by_hamming = {}
    for h in range(4):
        sel = [d for d in drift if d["hamming"] == h]
        if sel:
            by_hamming[str(h)] = dict(
                n=len(sel),
                rel_dist_mean=float(np.mean([d["rel_dist"] for d in sel])),
                rel_dist_max=float(np.max([d["rel_dist"] for d in sel])),
                cos_mean=float(np.mean([d["cos"] for d in sel])),
                cos_min=float(np.min([d["cos"] for d in sel])),
            )
    by_changed = {}
    for name in sorted({d["changed"] for d in drift}):
        sel = [d for d in drift if d["changed"] == name]
        by_changed[name] = dict(
            n=len(sel),
            rel_dist_mean=float(np.mean([d["rel_dist"] for d in sel])),
            cos_mean=float(np.mean([d["cos"] for d in sel])),
        )

    # --- factorial decomposition of DR vectors: additive vs interaction share
    def decomp(tensor):
        # tensor: (3,3,3,128) over sensor x waveform x liftoff
        mu = tensor.mean(axis=(0, 1, 2))
        total = float(((tensor - mu) ** 2).sum())
        def margin(axes):
            other = tuple(i for i in range(3) if i not in axes)
            m = tensor.mean(axis=other, keepdims=True)
            return float((((m - mu) ** 2).sum()) * int(np.prod([3 if i in other else 1 for i in range(3)])))
        mains = {ax: margin((ax,)) for ax in range(3)}
        twos = {}
        for (a, b, nm) in [(0, 1, "sensor_waveform"), (0, 2, "sensor_liftoff"), (1, 2, "waveform_liftoff")]:
            twos[nm] = margin((a, b)) - mains[a] - mains[b]
        main_sum = sum(mains.values())
        return dict(
            total_ss=total,
            main_share={n: mains[i] / total for i, n in enumerate(["sensor", "waveform", "liftoff"])},
            main_total_share=main_sum / total,
            two_way_share={k2: v / total for k2, v in twos.items()},
            interaction_plus_resid_share=1.0 - main_sum / total - sum(twos.values()) / total,
            two_way_total_share=sum(twos.values()) / total,
        )

    per_specimen = {}
    for sp in SPECIMENS:
        T = np.zeros((3, 3, 3, 128))
        for (s, spp, w, z), dr in DR.items():
            if spp == sp:
                T[SENSORS.index(s), WAVEFORMS.index(w), LIFTOFFS.index(z)] = dr
        per_specimen[sp] = decomp(T)

    # --- specimen separation vs condition drift (same units: DR distance)
    sep, drift3 = [], []
    for cond_s in SENSORS:
        for w in WAVEFORMS:
            for z in LIFTOFFS:
                vecs = [DR[(cond_s, sp, w, z)] for sp in SPECIMENS]
                for i in range(3):
                    for j in range(i + 1, 3):
                        sep.append(float(np.linalg.norm(vecs[i] - vecs[j])))
    for sp in SPECIMENS:
        for key, dr in DR.items():
            if key[1] == sp and hamming((key[0], key[2], key[3]), REF) == 3:
                drift3.append(float(np.linalg.norm(dr - DR[(REF[0], sp, REF[1], REF[2])])))
    sep_d, drift_d = np.array(sep), np.array(drift3)

    out = dict(
        n_scans=len(rows),
        drift_by_hamming=by_hamming,
        drift_by_changed_axes=by_changed,
        factorial_DR_per_specimen=per_specimen,
        specimen_separation_same_condition=dict(
            mean=float(sep_d.mean()), median=float(np.median(sep_d)), min=float(sep_d.min())
        ),
        condition_drift_hamming3_same_specimen=dict(
            mean=float(drift_d.mean()), median=float(np.median(drift_d)), max=float(drift_d.max())
        ),
        frac_drift3_exceeds_median_separation=float((drift_d > np.median(sep_d)).mean()),
        rows=rows,
        drift=drift,
    )
    np.savez(
        REPO / "proofs" / "diagnose_interaction_dr.npz",
        keys=np.array(["|".join(k) for k in DR.keys()]),
        DR=np.array([DR[k] for k in DR.keys()]),
    )
    (REPO / "proofs" / "diagnose_interaction.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in out if k not in ("rows", "drift")}, indent=2))


if __name__ == "__main__":
    main()
