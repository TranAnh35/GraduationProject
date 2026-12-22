"""eval_probe_suite.py — bo downstream mo rong do "ban do bao toan" cua latent.

Mot checkpoint -> feature extraction mot lan (cache npz theo tag), sau do:

  phys9       : Ridge latent -> 9 dai luong vat ly patch-level
                (t_peak, t_centroid, t_rise50, spec_centroid, dom_freq,
                decay_slope, ptp, resid_energy, zcr — mirror
                scratch/analyze_invariant.patch_quantities), R2 zero-shot
                tren 65 file test + R2 train tren pool.
  cond_clf    : LogReg latent -> tung truc condition (sensor/waveform/
                liftoff/specimen), train 1/2 pool file -> cham 1/2 con lai
                (do condition leakage in-distribution, khong dung test).
  defect      : LogReg/MLP latent -> defect patch presence, AUC tren test
                + per-file AUC trung binh theo nhom level.
  severity    : Ridge latent -> defect density max, Pearson/Spearman test.

Chay: python experiments/drivers/eval_probe_suite.py --ckpt <path> [--tag name]
"""
import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (average_precision_score,
                             roc_auc_score)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
DRIVERS = Path(__file__).resolve().parent
SCRATCH = REPO / "scratch"
for p in (str(REPO), str(DRIVERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_downstream import (  # noqa: E402
    extract_patches, file_entries, probe_defect_labels)
from eval_latent import load_defect_masks  # noqa: E402
from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.data.split import split_by_k  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402

PHYS9_NAMES = ["t_peak", "t_centroid", "t_rise50", "spec_centroid",
               "dom_freq", "decay_slope", "ptp", "resid_energy", "zcr"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Probe suite mo rong tren frozen latent")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--tag", default=None, help="ten cache/tag (mac dinh = ten run)")
    p.add_argument("--patches-per-file", type=int, default=384)
    p.add_argument("--coord-stride", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


def patch_quantities(p: np.ndarray) -> np.ndarray:
    """[N,5,5,T] -> [N,9] dai luong vat ly patch-level (mirror analyze_invariant)."""
    N = p.shape[0]
    tr = p.reshape(N, 25, -1).mean(axis=1).astype(np.float64)  # [N,T]
    tr = tr - np.median(tr, axis=1, keepdims=True)
    T = tr.shape[1]
    t = np.arange(T)
    out = np.zeros((N, 9), dtype=np.float64)
    for i in range(N):
        s = tr[i]
        env = np.abs(s)
        k = np.ones(5) / 5
        env_s = np.convolve(env, k, mode="same")
        out[i, 0] = np.argmax(env_s)
        es = env_s.sum() + 1e-9
        out[i, 1] = (t * env_s).sum() / es
        pk = env_s.max()
        above = np.nonzero(env_s > 0.5 * pk)[0]
        out[i, 2] = above[0] if len(above) else float(T)
        sp = np.abs(np.fft.rfft(s * np.hanning(T)))
        freqs = np.fft.rfftfreq(T)
        spsum = sp.sum() + 1e-9
        out[i, 3] = (freqs * sp).sum() / spsum
        out[i, 4] = freqs[np.argmax(sp)]
        ip = int(np.argmax(env_s))
        tail = env_s[ip:]
        tt = np.arange(len(tail))
        out[i, 5] = (np.polyfit(tt, np.log(tail + 1e-9), 1)[0]
                     if len(tail) > 4 and tail.sum() > 1e-9 else 0.0)
        out[i, 6] = s.max() - s.min()
        out[i, 7] = ((s - np.median(s)) ** 2).mean()
        zc = np.nonzero(np.diff(np.sign(s)))[0]
        out[i, 8] = len(zc) / T
    return out


def r2_score(y, p):
    ss_res = ((y - p) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    return float(1 - ss_res / max(ss_tot, 1e-12))


def extract_all(args, model, ds, entries, coords_all, masks, pool_set,
                test_set):
    """Trich feature + target tung file; cache npz."""
    tag = args.tag or Path(args.ckpt).parent.name
    cache = SCRATCH / f"suite_feat_{tag}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return [dict(r) for r in z["rows"]], True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    all_files = sorted(pool_set | test_set)
    rows = []
    for fi, fp in enumerate(all_files):
        entry = entries[fp]
        meta = entry["meta"]
        r = np.random.RandomState(args.seed + fi)
        coords = coords_all[r.choice(len(coords_all),
                                     size=min(args.patches_per_file,
                                              len(coords_all)),
                                     replace=False)]
        patches = extract_patches(entry, coords, ds)
        dens = probe_defect_labels(coords, ds.offsets,
                                   meta["specimen"].lower(), masks)
        if dens is None:
            continue
        lat = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(patches), args.batch_size):
                xb = torch.from_numpy(patches[i:i + args.batch_size]) \
                    .float().to(device)
                lat.append(model.encode_all(xb).mean(dim=1)
                           .float().cpu().numpy())
        lat = np.concatenate(lat)
        phys = patch_quantities(patches)
        rows.append({
            "file": fp, "name": Path(fp).name,
            "in_pool": fp in pool_set,
            "specimen": meta["specimen"], "sensor": meta["sensor"],
            "waveform": meta["waveform"], "liftoff": meta["liftoff"],
            "lat": lat.astype(np.float32),
            "phys": phys.astype(np.float32),
            "y": (dens.max(axis=1) > 0).astype(np.int64),
            "dens": dens.max(axis=1).astype(np.float32),
        })
        print(f"[{fi+1}/{len(all_files)}] {Path(fp).name}", flush=True)
    SCRATCH.mkdir(exist_ok=True)
    np.savez_compressed(cache, rows=np.array(rows, dtype=object))
    return rows, False


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.tdms"),
                             recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    split = split_by_k(files)
    pool_set = set(split["source_pool"])
    test_set = {fp for groups in split["test_groups"].values()
                for fps in groups.values() for fp in fps}
    test_k = {}
    for kkey, groups in split["test_groups"].items():
        k = int(kkey.split("=")[1])
        for fps in groups.values():
            for fp in fps:
                test_k[fp] = k

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = CrossConditionConfig(**{k: v for k, v in ckpt["config"].items()
                                  if k in CrossConditionConfig.__dataclass_fields__})

    ds = PairedPECTDataset(
        file_paths=sorted(pool_set | test_set), grid_stride=cfg.grid_stride,
        samples_per_epoch=None, num_partitions=1,
        star_radii=tuple(cfg.star_radii),
        seed=args.seed, allowed_file_pairs=None)
    entries = file_entries(ds)
    coords_all = ds.coords[:: max(1, args.coord_stride)]
    masks = load_defect_masks(REPO)

    model = CrossConditionJEPA(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    rows, cached = extract_all(args, model, ds, entries, coords_all,
                               masks, pool_set, test_set)
    print(f"features: {len(rows)} files (cached={cached})", flush=True)

    tr = [r for r in rows if r["in_pool"]]
    te = [r for r in rows if not r["in_pool"]]
    Xtr = np.concatenate([r["lat"] for r in tr])
    Xte = np.concatenate([r["lat"] for r in te])
    Ytr = np.concatenate([r["y"] for r in tr])
    Yte = np.concatenate([r["y"] for r in te])
    Ptr = np.concatenate([r["phys"] for r in tr])
    Pte = np.concatenate([r["phys"] for r in te])
    Dtr = np.concatenate([r["dens"] for r in tr])
    Dte = np.concatenate([r["dens"] for r in te])

    result = {"ckpt": args.ckpt, "tokenizer": cfg.tokenizer_type,
              "n_pool": len(tr), "n_test": len(te)}

    # ---------- phys9 ----------
    sc = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = sc.transform(Xtr), sc.transform(Xte)
    phys_res = {}
    for j, name in enumerate(PHYS9_NAMES):
        ridge = Ridge(alpha=1.0).fit(Xtr_s, Ptr[:, j])
        p_tr = ridge.predict(Xtr_s)
        p_te = ridge.predict(Xte_s)
        phys_res[name] = {
            "r2_train": round(r2_score(Ptr[:, j], p_tr), 4),
            "r2_test": round(r2_score(Pte[:, j], p_te), 4),
        }
    result["phys9"] = phys_res
    print("\n=== phys9 R2 (train pool / zero-shot test) ===")
    for name in PHYS9_NAMES:
        e = phys_res[name]
        print(f"  {name:<14} train={e['r2_train']:>7.3f}  test={e['r2_test']:>7.3f}")

    # phys9 test R2 theo nhom waveform
    wf_groups = {}
    for r in te:
        wf_groups.setdefault(r["waveform"], []).append(r)
    phys_by_wf = {}
    for wf, rs in wf_groups.items():
        Xg = np.concatenate([r["lat"] for r in rs])
        Pg = np.concatenate([r["phys"] for r in rs])
        Xg_s = sc.transform(Xg)
        phys_by_wf[wf] = {
            name: round(r2_score(Pg[:, j],
                                 Ridge(alpha=1.0).fit(Xtr_s, Ptr[:, j])
                                 .predict(Xg_s)), 4)
            for j, name in enumerate(PHYS9_NAMES)}
    result["phys9_by_waveform"] = phys_by_wf

    # ---------- cond_clf (pool split, in-distribution) ----------
    rng = np.random.RandomState(args.seed)
    pool_files = sorted({r["file"] for r in tr})
    half = rng.permutation(len(pool_files))[: len(pool_files) // 2]
    set_a = {pool_files[i] for i in half}
    trA = [r for r in tr if r["file"] in set_a]
    trB = [r for r in tr if r["file"] not in set_a]
    XA = np.concatenate([r["lat"] for r in trA])
    XB = np.concatenate([r["lat"] for r in trB])
    scA = StandardScaler().fit(XA)
    cond_res = {}
    for axis in ("sensor", "waveform", "liftoff", "specimen"):
        yA = np.concatenate([np.full(len(r["lat"]), r[axis], dtype=object)
                             for r in trA])
        yB = np.concatenate([np.full(len(r["lat"]), r[axis], dtype=object)
                             for r in trB])
        clf = LogisticRegression(max_iter=1000).fit(scA.transform(XA), yA)
        acc = float((clf.predict(scA.transform(XB)) == yB).mean())
        cond_res[axis] = round(acc, 4)
    result["cond_clf_pool_split"] = cond_res
    print("\n=== cond_clf accuracy (pool file split) ===")
    for k, v in cond_res.items():
        print(f"  {k:<10} {v:.3f}")

    # ---------- defect presence ----------
    probes = {
        "logreg": LogisticRegression(max_iter=1000).fit(Xtr_s, Ytr),
        "mlp": MLPClassifier(hidden_layer_sizes=(64,), max_iter=300,
                             early_stopping=True, random_state=0)
        .fit(Xtr_s, Ytr),
    }
    defect_res = {}
    for pname, clf in probes.items():
        s = clf.predict_proba(Xte_s)[:, 1]
        per_file = []
        off = 0
        for r in te:
            n = len(r["lat"])
            sf = s[off:off + n]
            if len(np.unique(r["y"])) > 1:
                per_file.append({
                    "file": r["name"], "waveform": r["waveform"],
                    "sensor": r["sensor"], "liftoff": r["liftoff"],
                    "specimen": r["specimen"],
                    "auc": round(float(roc_auc_score(r["y"], sf)), 4)})
            off += n
        defect_res[pname] = {
            "auc_overall": round(float(roc_auc_score(Yte, s)), 4),
            "ap_overall": round(float(average_precision_score(Yte, s)), 4),
            "per_file": per_file,
        }
    result["defect_presence"] = defect_res
    print("\n=== defect presence (zero-shot test) ===")
    for pname, e in defect_res.items():
        print(f"  {pname:<7} AUC={e['auc_overall']:.3f} AP={e['ap_overall']:.3f}")

    # ---------- severity ----------
    sev = Ridge(alpha=1.0).fit(Xtr_s, Dtr)
    p_te = sev.predict(Xte_s)
    sev_res = {
        "pearson": round(float(pearsonr(Dte, p_te)[0]), 4),
        "spearman": round(float(spearmanr(Dte, p_te)[0]), 4),
        "r2": round(r2_score(Dte, p_te), 4),
    }
    result["severity"] = sev_res
    print(f"\n=== severity (density) ===  pearson={sev_res['pearson']:.3f} "
          f"spearman={sev_res['spearman']:.3f} r2={sev_res['r2']:.3f}")

    out_dir = args.out_dir or str(
        Path(args.ckpt).parent.parent.parent / "eval" /
        f"{Path(args.ckpt).parent.name}_suite")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "suite.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"\njson -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
