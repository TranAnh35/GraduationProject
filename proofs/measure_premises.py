"""Measure the empirical status of the premises used by proofs/Proofs/*.lean.

Outputs proofs/premise_measurements.json. Sections:
  * factorial ANOVA of log median peak-to-peak per scan (additivity of
    condition/specimen effects for this summary statistic),
  * affine-fit residual and centre-minus-ring contrast of the log-ptp field
    (curvature of the background field at ring scale),
  * spectral condition-token sufficiency: ridge decode of the scan response
    from the 24-d corner spectral token, leave-one-factor-level-out,
  * defect residual size: std(defect waveform - median background waveform)
    relative to the background peak-to-peak, on canonical-load scans.
"""

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.data.waveform_io import (  # noqa: E402
    linear_time_resample,
    read_tdms_1d_waveforms,
)

SENSORS = ["Hall_Air_Core", "Hall_Pot_Core", "TMR"]
SPECIMENS = ["Corrosion", "Rivet_v1", "Rivet_v2"]
WAVEFORMS = ["Square", "Gauss", "Chirp"]
LIFTOFFS = ["z1", "z2", "z3"]


def meta_of(path: Path):
    parts = path.parts
    sensor = next(s for s in SENSORS if s in parts)
    specimen = next(s for s in SPECIMENS if s in parts)
    waveform = next(w for w in WAVEFORMS if w in parts)
    liftoff = next(z for z in LIFTOFFS if ("_" + z + "_") in path.name or ("_" + z + ".") in path.name)
    return sensor, specimen, waveform, liftoff


def spectral_token(waves_25x500: np.ndarray) -> np.ndarray:
    """Replicate _extract_spectral_features on a 5x5 corner patch (raw 500 -> 128)."""
    x = linear_time_resample(waves_25x500.mean(axis=0, keepdims=True), n_out=128)[0].astype(np.float64)
    x = x - x.mean()
    X = np.fft.rfft(x)
    harm = X[1:9]
    energy = harm.real**2 + harm.imag**2
    ratio = energy / (energy.sum() + 1e-8)
    w = np.sqrt(ratio + 1e-12)
    mag = np.abs(harm) + 1e-12
    cos = w * harm.real / mag
    sin = w * harm.imag / mag
    return np.concatenate([cos, sin, ratio])


def main():
    files = sorted((REPO / "data").rglob("*.tdms"))
    files = [f for f in files if any(s in f.parts for s in SENSORS)]
    rows = []
    tokens, responses, keys = [], [], []
    norm_stats = []  # per-scan (mean, population std) of the peak-normalised median waveform
    curvature_ratios, ring_diffs = [], []
    for k, f in enumerate(files):
        sensor, specimen, waveform, liftoff = meta_of(f)
        data = read_tdms_1d_waveforms(str(f), target_time_samples=500, normalization="none")
        if data.shape[0] < 90300:  # last raster point is truncated in the TDMS stream
            data = np.vstack([data, data[-1:]])
        ptp = data.max(axis=1) - data.min(axis=1)
        grid = ptp.reshape(300, 301)
        med_ptp = float(np.median(ptp))
        rows.append(
            dict(sensor=sensor, specimen=specimen, waveform=waveform, liftoff=liftoff, med_ptp=med_ptp)
        )
        responses.append(np.log(med_ptp))
        keys.append((sensor, specimen, waveform, liftoff))
        # pipelineNorm perturbations (P7): mean/std of the peak-normalised
        # median background waveform of this scan, sampled over the grid.
        x_med = np.median(data[::997], axis=0).astype(np.float64)
        xn = x_med / (np.max(np.abs(x_med)) + 1e-12)
        norm_stats.append((float(xn.mean()), float(xn.std())))
        g = data.reshape(300, 301, 500)
        tokens.append(spectral_token(g[:5, :5].reshape(25, 500)))
        # curvature: affine fit of log-ptp field (stride-10 subsample)
        field = np.log(grid + 1e-12)
        ys, xs = np.mgrid[0:300:10, 0:301:10]
        vals = field[::10, ::10].ravel()
        A = np.column_stack([np.ones_like(vals), xs.ravel(), ys.ravel()])
        coef, *_ = np.linalg.lstsq(A, vals, rcond=None)
        resid = vals - A @ coef
        curvature_ratios.append(float(resid.std() / (vals.std() + 1e-12)))
        # centre-minus-ring at stride-15 interior points, ring offsets +-7 px
        offs = [(7, 0), (-7, 0), (0, 7), (0, -7), (7, 7), (7, -7), (-7, 7), (-7, -7)]
        diffs = []
        for y in range(20, 280, 15):
            for x in range(20, 281, 15):
                ring = np.mean([field[y + dy, x + dx] for dy, dx in offs])
                diffs.append(field[y, x] - ring)
        ring_diffs.extend(np.abs(diffs).tolist())
        del data, g, ptp, grid, field
        if (k + 1) % 10 == 0:
            print(f"{k + 1}/{len(files)} scans", flush=True)

    # ---- factorial ANOVA on log median ptp: tensor [sensor, specimen, waveform, liftoff]
    T = np.zeros((3, 3, 3, 3))
    for (s, sp, w, z), r in zip(keys, responses):
        T[SENSORS.index(s), SPECIMENS.index(sp), WAVEFORMS.index(w), LIFTOFFS.index(z)] = r
    total_ss = float(((T - T.mean()) ** 2).sum())

    def ss_effect(axes_keep):
        # sum of squares attributable to margins over axes_keep (all interactions among them)
        axes_mean = tuple(i for i in range(4) if i not in axes_keep)
        m = T.mean(axis=axes_mean, keepdims=True)
        base = T.mean(axis=tuple(range(4)), keepdims=True)
        return float((((m - base) ** 2).sum()) * int(np.prod([3 if i in axes_mean else 1 for i in range(4)])))

    def share(name, axes):
        return {name: ss_effect(axes) / total_ss} if total_ss > 0 else {name: 0.0}

    anova = {}
    for ax, name in [(0, "sensor"), (1, "specimen"), (2, "waveform"), (3, "liftoff")]:
        anova[name] = ss_effect((ax,)) / total_ss
    # interactions among condition axes
    cond2 = [ss_effect(a) - ss_effect((a[0],)) - ss_effect((a[1],)) for a in [(0, 2), (0, 3), (2, 3)]]
    # specimen x condition two-ways
    spec2 = [ss_effect((1, a)) - ss_effect((1,)) - ss_effect((a,)) for a in [0, 2, 3]]
    main_sum = sum(anova.values())
    anova["condition_internal_2way_share"] = float(sum(cond2) / total_ss)
    anova["specimen_x_condition_2way_share"] = float(sum(spec2) / total_ss)
    anova["higher_order_and_residual_share"] = float(1.0 - main_sum - sum(cond2) / total_ss - sum(spec2) / total_ss)
    anova["specimen_x_condition_by_axis"] = {
        n: float(v / total_ss) for n, v in zip(["sensor", "waveform", "liftoff"], spec2)
    }

    # ---- token sufficiency: ridge token -> log median ptp, leave-one-level-out
    X = np.array(tokens)
    y = np.array(responses)
    Xm = X.mean(axis=0)
    Xc = X - Xm
    alpha = 1.0
    coef = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - y.mean()))
    pred = y.mean() + Xc @ coef
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    token = {"in_sample_r2": 1.0 - ss_res / ss_tot}
    key_arr = np.array(keys, dtype=object)
    axes_names = ["sensor", "specimen", "waveform", "liftoff"]
    for ax in range(4):
        r2s = []
        for lev in sorted(set(key_arr[:, ax])):
            tr = key_arr[:, ax] != lev
            te = ~tr
            mu = X[tr].mean(axis=0)
            ymu = y[tr].mean()
            c = np.linalg.solve((X[tr] - mu).T @ (X[tr] - mu) + alpha * np.eye(X.shape[1]),
                                 (X[tr] - mu).T @ (y[tr] - ymu))
            p = ymu + (X[te] - mu) @ c
            r2s.append(1.0 - float(((y[te] - p) ** 2).sum()) / float(((y[te] - y[te].mean()) ** 2).sum()))
        token[f"lolo_r2_{axes_names[ax]}"] = float(np.mean(r2s))

    out = {
        "n_scans": len(rows),
        "anova_log_median_ptp": anova,
        "curvature": {
            "affine_resid_std_over_field_std_median": float(np.median(curvature_ratios)),
            "centre_ring_absdiff_median_logptp": float(np.median(ring_diffs)),
            "centre_ring_absdiff_p90_logptp": float(np.percentile(ring_diffs, 90)),
        },
        "token_sufficiency": token,
    }

    # ---- defect residual size on canonical scans (subset)
    from src.data.preprocessing import preprocess_file

    masks = {
        "Corrosion": REPO / "data/ground_truth/corrosion/corrosion_gt_mask.npy",
        "Rivet_v1": REPO / "data/ground_truth/rivet_v1/rivet_v1_gt_mask.npy",
        "Rivet_v2": REPO / "data/ground_truth/rivet_v2/rivet_v2_gt_mask.npy",
    }
    rng = np.random.RandomState(0)
    ratios, corrs = [], []
    for f in files:
        sensor, specimen, waveform, liftoff = meta_of(f)
        if sensor != "Hall_Air_Core" or liftoff != "z1":
            continue
        cs = preprocess_file(str(f))
        mask = np.load(masks[specimen])
        d_idx = np.argwhere(mask == 1)
        b_idx = np.argwhere(mask == 0)
        if len(d_idx) == 0:
            continue
        d_sel = d_idx[rng.choice(len(d_idx), size=min(2000, len(d_idx)), replace=False)]
        b_sel = b_idx[rng.choice(len(b_idx), size=min(5000, len(b_idx)), replace=False)]
        dw = cs[d_sel[:, 0], d_sel[:, 1]]
        bw = cs[b_sel[:, 0], b_sel[:, 1]]
        bg_med = np.median(bw, axis=0)
        resid = dw - bg_med
        ratios.append(float(resid.std() / (bg_med.max() - bg_med.min() + 1e-12)))
        dmean = dw.mean(axis=0)
        corrs.append(float(np.corrcoef(dmean, bg_med)[0, 1]))
        del cs, dw, bw
    out["defect_residual"] = {
        "n_scans": len(ratios),
        "resid_std_over_bg_ptp_median": float(np.median(ratios)) if ratios else None,
        "resid_std_over_bg_ptp_min": float(np.min(ratios)) if ratios else None,
        "resid_std_over_bg_ptp_max": float(np.max(ratios)) if ratios else None,
        "defect_vs_bg_waveform_corr_median": float(np.median(corrs)) if corrs else None,
    }

    # ---- P7: pipelineNorm perturbation sizes (delta_m, delta_s relative to s)
    # Within one specimen, across all 27 conditions: spread of the peak-normalised
    # mean/std. `pipelineNorm_close` needs the std perturbation below the std level.
    dm_rel, ds_rel = [], []
    for sp in SPECIMENS:
        idx = [i for i, k in enumerate(keys) if k[1] == sp]
        ms = np.array([norm_stats[i][0] for i in idx])
        ss = np.array([norm_stats[i][1] for i in idx])
        dm_rel.append(float((ms.max() - ms.min()) / (ss.mean() + 1e-12)))
        ds_rel.append(float((ss.max() - ss.min()) / (ss.mean() + 1e-12)))
    out["pipeline_norm_perturbation"] = {
        "within_specimen_delta_mean_over_stdlevel": {sp: v for sp, v in zip(SPECIMENS, dm_rel)},
        "within_specimen_delta_std_over_stdlevel": {sp: v for sp, v in zip(SPECIMENS, ds_rel)},
        "note": "spread (max-min) across 27 conditions within specimen, in units of the mean std level; compare with the delta_s < s hypothesis of pipelineNorm_close",
    }

    # ---- P1 (epsilon): defect-response interaction, reusing diagnose_interaction.json
    diag_path = REPO / "proofs" / "diagnose_interaction.json"
    if diag_path.is_file():
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        eps_rel = {}
        for sp, fac in diag.get("factorial_DR_per_specimen", {}).items():
            # interaction_plus_resid confounds interaction with the (unreplicated) residual
            eps_rel[sp] = float(np.sqrt(fac.get("interaction_plus_resid_share", 0.0)))
        drift_rows = diag.get("drift", [])
        def med_cos(axis):
            vals = [r["cos_aligned"] for r in drift_rows if r.get("changed") == axis]
            return float(np.median(vals)) if vals else None
        out["defect_interaction_epsilon"] = {
            "epsilon_rel_rms_per_specimen": eps_rel,
            "aligned_cos_median_by_single_axis_change": {
                "sensor": med_cos("sensor"),
                "waveform": med_cos("waveform"),
                "liftoff": med_cos("liftoff"),
            },
            "note": "epsilon_rel_rms = sqrt(interaction+resid share of defect-response variation); residual is confounded because each (condition, specimen) cell has exactly one scan",
        }

    # ---- P10: registration coverage + corner defect-free check (proxy; correctness
    # of the rotation/flip/crop values themselves still needs a visual/CAD overlay audit)
    try:
        from src.data.preprocessing import get_transform_table, match_transform
        table = get_transform_table(
            csv_path=str(REPO / "data" / "ground_truth" / "raw_tdms_rotate_crop.csv"))
        records = {}
        n_matched = 0
        for f in files:
            try:
                t = match_transform(str(f), table)
                records[str(f)] = {
                    "rotation_deg": t["rotation_deg"],
                    "flip_lr": t["flip_lr"],
                    "flip_ud": t["flip_ud"],
                    "crop": [t["crop_top"], t["crop_bottom"], t["crop_left"], t["crop_right"]],
                    "match_strategy": t["match_strategy"],
                    "source_key": t["source_key"],
                }
                n_matched += 1
            except ValueError:
                pass
        strategies = {}
        for rec in records.values():
            strategies[rec["match_strategy"]] = strategies.get(rec["match_strategy"], 0) + 1
        corner_frac = {}
        for sp in SPECIMENS:
            mask = np.load(masks[sp])
            blocks = [mask[:5, :5], mask[:5, -5:], mask[-5:, :5], mask[-5:, -5:]]
            corner_frac[sp] = float(np.mean([float((b == 1).mean()) for b in blocks]))
        out["registration_p10"] = {
            "n_files_audited": len(files),
            "n_matched": n_matched,
            "match_strategies": strategies,
            "corner5x5_defect_pixel_fraction": corner_frac,
            "note": "coverage + corner check only; per-file rotation/flip correctness is NOT verified by this",
        }
    except Exception as exc:  # keep the other measurements usable if GT files are absent
        out["registration_p10"] = {"error": f"{type(exc).__name__}: {exc}"}

    (REPO / "proofs" / "premise_measurements.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
