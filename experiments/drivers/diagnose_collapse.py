"""Chẩn đoán sụp đổ biểu diễn: phổ PCA của latent trained vs random trên cùng tokenizer.

Trả lời: chiều nào chiếm phương sai, PC1 trùng với defect/condition/file tới đâu.
Chạy trên checkpoint A0 không-residual fold 0 và bản random cùng cấu hình.

    python experiments/drivers/diagnose_collapse.py
Output: experiments/rebuild/collapse_diag.json
"""
from __future__ import annotations

import glob
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402
from src.data.split import extract_file_metadata, leave_one_cell_out, split_by_k  # noqa: E402
from src.data.topologies import get_spatial_topology_offsets  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402

GT_DIRS = {"Corrosion": "corrosion", "Rivet_v1": "rivet_v1", "Rivet_v2": "rivet_v2"}


def grid(shape, stride):
    rr, cc = np.meshgrid(np.arange(0, shape[0], stride), np.arange(0, shape[1], stride), indexing="ij")
    return np.stack([rr.reshape(-1), cc.reshape(-1)], axis=1)


def patches_for(cscan, coords, radii=(2, 4, 7)):
    offsets = get_spatial_topology_offsets("concentric_star", tuple(radii), 5)
    pad = int(np.max(np.abs(offsets))) or 1
    padded = np.pad(cscan, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    rr = coords[:, 0:1] + pad + offsets[None, :, 0]
    cc = coords[:, 1:2] + pad + offsets[None, :, 1]
    return padded[rr, cc]


def encode(model, cscan, coords):
    out = []
    with torch.no_grad():
        for s in range(0, len(coords), 2048):
            p = patches_for(cscan, coords[s:s + 2048])
            x = torch.from_numpy(np.ascontiguousarray(p.reshape(-1, 5, 5, p.shape[-1])))
            out.append(model.extract_features(x).float().numpy())
    return np.concatenate(out)


def analyse(Z, y, files_meta):
    pca = PCA().fit(Z)
    scores = pca.transform(Z)
    eig = pca.explained_variance_ratio_
    res = {
        "eff_rank_participation": float((pca.explained_variance_.sum() ** 2)
                                        / float((pca.explained_variance_ ** 2).sum())),
        "top5_var_share": [float(x) for x in eig[:5]],
        "cumvar_top1": float(eig[0]), "cumvar_top5": float(eig[:5].sum()),
        "cumvar_top10": float(eig[:10].sum()),
        "pc_defect_auc": [],
        "pc_file_eta2": [],
    }
    y = np.asarray(y)
    valid = (y == 0) | (y == 1)
    if valid.sum() and y[valid].min() != y[valid].max():
        for j in range(5):
            auc = roc_auc_score(y[valid], scores[valid, j])
            res["pc_defect_auc"].append(float(max(auc, 1 - auc)))
    file_ids = np.array([m["sensor"] + "/" + m["waveform"] + "/" + m["liftoff"] for m in files_meta])
    for j in range(3):
        grand = scores[:, j].mean()
        ss_tot = float(((scores[:, j] - grand) ** 2).sum())
        ss_btw = 0.0
        for f in np.unique(file_ids):
            m = file_ids == f
            ss_btw += int(m.sum()) * float((scores[m, j].mean() - grand) ** 2)
        res["pc_file_eta2"].append(float(ss_btw / max(ss_tot, 1e-30)))
    # Đồng nhất theo pixel sound chỉ cho eta2 file (defect là ngoại lệ nhỏ)
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Collapse diagnosis")
    ap.add_argument("--checkpoint", default=str(ROOT / "experiments/rebuild/runs/A0_fold0_noresid_fold0/checkpoint.pt"))
    ap.add_argument("--fold", type=int, default=0)
    args = ap.parse_args()
    fold_idx = args.fold
    files = sorted(glob.glob(str(ROOT / "data" / "**" / "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    split = split_by_k(files)
    fold = leave_one_cell_out(split["source_pool"])[fold_idx]
    train_files = list(fold["train"])
    gt_by = {s: np.load(ROOT / "data" / "ground_truth" / GT_DIRS[s] / f"{GT_DIRS[s]}_gt_mask.npy")
             for s in GT_DIRS}
    cscans = {p: load_canonical_cscan_from_tdms(file_path=p, apply_transforms=True) for p in train_files}

    ck = torch.load(args.checkpoint,
                    map_location="cpu", weights_only=False)
    cfg = CrossConditionConfig(**{k: v for k, v in ck["config"].items()
                                  if k in CrossConditionConfig.__dataclass_fields__})

    results = {}
    for label, random_init in (("trained_A0", False), ("random_RND", True)):
        torch.manual_seed(999 if random_init else 0)
        model = CrossConditionJEPA(cfg)
        if not random_init:
            model.load_state_dict(ck["model_state"])
        model.eval()
        Zs, ys, metas = [], [], []
        for p in train_files:
            meta = extract_file_metadata(p)
            coords = grid(cscans[p].shape, 4)
            Zs.append(encode(model, cscans[p], coords))
            ys.append(gt_by[meta["specimen"]][coords[:, 0], coords[:, 1]])
            metas.extend([meta] * len(coords))
        Z = np.concatenate(Zs); y = np.concatenate(ys)
        results[label] = analyse(Z, y, metas)
        print(label, json.dumps(results[label], indent=1), flush=True)

    tag = Path(args.checkpoint).parent.name
    out = ROOT / "experiments" / "rebuild" / f"collapse_diag_{tag}.json"
    out.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"đã ghi {out}", flush=True)


if __name__ == "__main__":
    main()
