"""eval_anomaly.py — Task A: anomaly detection bằng prediction residual (JEPA).

Câu hỏi downstream: latent có đủ thông tin để phát hiện anomaly (defect)
bất chấp condition không — không cần label khi train, GT mask chỉ để chấm.

Cơ chế chấm: trên các cặp directed có đúng một đầu ∈ val fold (condition
chưa thấy trong train của fold), mỗi toạ độ cho patch (x_a, x_b) cùng vị
trí vật lý khác condition. Anomaly score candidates:

- `pred_err_mean/max`: ||H_pred_b - H_tgt_b|| trên 9 target probe — predictor
  phải "bịa" latent của B từ context của A; defect phá vỡ quan hệ A↔B nên
  residual tăng tại vị trí defect.
- `latent_gap_mean/max`: ||z_a - z_b|| per-probe trên latent context encoder
  — latent bất biến-condition tốt thì gap nhỏ ở vùng thường, lớn ở defect.
- `sig_*`: baseline từ tín hiệu thô (3 đại lượng vật lý per-probe, mean/max)
  — defect có thể tự lộ qua năng lượng/biên độ mà không cần model.

Nhãn: mật độ defect GT (data/ground_truth) max trên 25 probe của patch,
binary = >0. Chấm AP + AUC pooled và theo từng file val. `--rnd` chấm thêm
encoder+predictor khởi tạo ngẫu nhiên cùng config (cổng tương đối bắt buộc).

Mỗi patch được chấm qua `--mask-rounds` split ctx/tgt khác nhau (xáo thứ tự
mẫu -> mask_sel deterministic của eval mode đổi) rồi trung bình — giảm phương
sai do một split mask cụ thể.
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

REPO = Path(__file__).resolve().parents[2]
DRIVERS = Path(__file__).resolve().parent
for p in (str(REPO), str(DRIVERS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_latent import (  # noqa: E402
    defect_density_targets, load_defect_masks, probe_physical_targets)
from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.data.split import leave_one_cell_out, split_by_k  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402

SIG_NAMES = ["log_amp_rel_bg", "log_resid_energy", "log_peak_rel_bg"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Task A anomaly detection eval")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--coord-stride", type=int, default=4,
                   help="bước nhảy toạ độ trong mỗi cặp (mặc định 4)")
    p.add_argument("--mask-rounds", type=int, default=2,
                   help="số split ctx/tgt khác nhau mỗi patch được chấm")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rnd", action="store_true")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


def crossing_pairs(ds, train_set, val_set):
    """Cặp directed có đúng một đầu trong val (cùng specimen do dataset)."""
    out = []
    for pi, (sa, sb) in enumerate(ds.directed_pairs):
        a_val = sa["file_path"] in val_set
        b_val = sb["file_path"] in val_set
        if a_val != b_val:
            val_file = sa["file_path"] if a_val else sb["file_path"]
            out.append((pi, val_file, "val->train" if a_val else "train->val"))
    return out


def sample_eff_indices(ds, pairs, coord_stride, seed):
    """eff_idx cho mọi cặp × toạ độ stride; trả (eff, pair_pos_in_list)."""
    rng = np.random.RandomState(seed)
    coord_idx = np.arange(0, ds.coords_per_pair, coord_stride)
    effs, owners = [], []
    for pos, (pi, _vf, _d) in enumerate(pairs):
        base = int(pi) * ds.coords_per_pair
        for ci in coord_idx:
            effs.append(base + int(ci))
            owners.append(pos)
    order = rng.permutation(len(effs))
    return (np.array(effs, dtype=np.int64)[order],
            np.array(owners, dtype=np.int64)[order])


def batch_patches(ds, effs):
    xa, xb = [], []
    for e in effs:
        item = ds[int(e)]
        xa.append(item["x_a"])
        xb.append(item["x_b"])
    return torch.stack(xa), torch.stack(xb)


def score_round(model, ds, effs, device, bs):
    """Một round chấm: trả dict score -> [N] theo thứ tự effs đầu vào."""
    n = len(effs)
    keys = (["pred_err_mean", "pred_err_max", "latent_gap_mean", "latent_gap_max"]
            + [f"sig_{nm}_{stat}" for nm in SIG_NAMES for stat in ("mean", "max")])
    acc = {k: np.zeros(n, dtype=np.float64) for k in keys}
    model.eval()
    with torch.no_grad():
        for i in range(0, n, bs):
            sl = slice(i, min(i + bs, n))
            xa, xb = batch_patches(ds, effs[sl])
            xa, xb = xa.to(device), xb.to(device)
            out = model(xa, xb)
            d = (out["H_pred_b"] - out["H_tgt_b"]).abs().mean(-1)  # [B,9]
            acc["pred_err_mean"][sl] = d.mean(1).cpu().numpy()
            acc["pred_err_max"][sl] = d.amax(1).cpu().numpy()
            ha = model.encode_all(xa)
            hb = model.encode_all(xb)
            gap = (ha - hb).norm(dim=-1)                          # [B,25]
            acc["latent_gap_mean"][sl] = gap.mean(1).cpu().numpy()
            acc["latent_gap_max"][sl] = gap.amax(1).cpu().numpy()
            phys = probe_physical_targets(xb).cpu().numpy()        # [B,25,3]
            for j, nm in enumerate(SIG_NAMES):
                acc[f"sig_{nm}_mean"][sl] = phys[:, :, j].mean(1)
                acc[f"sig_{nm}_max"][sl] = phys[:, :, j].max(1)
    return acc


def evaluate_scores(scores, labels, groups):
    """AP/AUC cho từng score: pooled + theo group (file val)."""
    pos = labels > 0
    res = {}
    for name, s in scores.items():
        entry = {}
        if pos.sum() > 0 and (~pos).sum() > 0:
            entry["pooled"] = {
                "ap": round(float(average_precision_score(pos, s)), 4),
                "auc": round(float(roc_auc_score(pos, s)), 4),
                "frac_pos": round(float(pos.mean()), 4),
                "n": int(len(s)),
            }
            per = {}
            for g in np.unique(groups):
                m = groups == g
                if pos[m].sum() > 0 and (~pos[m]).sum() > 0:
                    per[str(g)] = {
                        "ap": round(float(average_precision_score(pos[m], s[m])), 4),
                        "auc": round(float(roc_auc_score(pos[m], s[m])), 4),
                        "frac_pos": round(float(pos[m].mean()), 4),
                        "n": int(m.sum()),
                    }
            entry["per_val_file"] = per
        else:
            entry["pooled"] = "degenerate (không đủ mẫu dương/âm)"
        res[name] = entry
    return res


def run_model(model, ds, pairs, args, device, masks):
    effs, owners = sample_eff_indices(ds, pairs, args.coord_stride, args.seed)
    # label một lần cho toàn bộ effs (owner -> val_file, direction)
    dens, covered = defect_density_targets(ds, effs, masks)
    dmax = dens.max(axis=1)
    labels = dmax
    groups = np.array([pairs[o][1] for o in owners])
    directions = np.array([pairs[o][2] for o in owners])

    n = len(effs)
    acc = None
    for r in range(args.mask_rounds):
        # xáo thứ tự -> mask_sel của eval mode gán split khác cho mỗi mẫu
        perm = np.random.RandomState(args.seed + 1000 * (r + 1)).permutation(n)
        sub = score_round(model, ds, effs[perm], device, args.batch_size)
        if acc is None:
            acc = {k: np.zeros(n) for k in sub}
        for k in sub:
            acc[k][perm] += sub[k] / args.mask_rounds

    keep = covered & np.isfinite(dmax)
    scores = {k: v[keep] for k, v in acc.items()}
    lab = labels[keep]
    grp = groups[keep]
    out = {
        "n_patches": int(keep.sum()),
        "n_dropped_no_mask": int((~covered).sum()),
        "coord_stride": args.coord_stride,
        "mask_rounds": args.mask_rounds,
        "scores": evaluate_scores(scores, lab, grp),
        "per_direction": {},
    }
    for dname in ("train->val", "val->train"):
        m = directions[keep] == dname
        if m.sum() > 10:
            out["per_direction"][dname] = evaluate_scores(
                {k: v[m] for k, v in scores.items()}, lab[m], grp[m])
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    pool = split_by_k(files)["source_pool"]
    fold = leave_one_cell_out(pool)[args.fold]
    train_set, val_set = set(fold["train"]), set(fold["val"])

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = CrossConditionConfig(**{
        k: v for k, v in ckpt["config"].items()
        if k in CrossConditionConfig.__dataclass_fields__})

    ds = PairedPECTDataset(
        file_paths=pool, grid_stride=cfg.grid_stride, samples_per_epoch=None,
        num_partitions=1, star_radii=tuple(cfg.star_radii), seed=args.seed,
        allowed_file_pairs=None)
    masks = load_defect_masks(REPO)
    pairs = crossing_pairs(ds, train_set, val_set)
    print(f"[anomaly] fold={args.fold} crossing_pairs={len(pairs)} "
          f"val={sorted(val_set)} device={device}", flush=True)

    model = CrossConditionJEPA(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    result = {"ckpt": args.ckpt, "fold": args.fold, "trained": run_model(
        model, ds, pairs, args, device, masks)}

    if args.rnd:
        rnd = CrossConditionJEPA(cfg).to(device)
        result["rnd"] = run_model(rnd, ds, pairs, args, device, masks)

    out_dir = args.out_dir or str(
        Path(args.ckpt).parent.parent.parent / "eval" /
        f"{Path(args.ckpt).parent.name}_anomaly")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "anomaly.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    # bảng tóm tắt pooled AP/AUC
    print(f"\n{'score':<28} {'AP':>7} {'AUC':>7} {'frac+':>6}")
    for name, entry in result["trained"]["scores"].items():
        p = entry.get("pooled")
        if isinstance(p, dict):
            print(f"{name:<28} {p['ap']:>7.4f} {p['auc']:>7.4f} {p['frac_pos']:>6.3f}")
        else:
            print(f"{name:<28} {p}")
    if args.rnd:
        print("\n-- RND --")
        for name, entry in result["rnd"]["scores"].items():
            p = entry.get("pooled")
            if isinstance(p, dict):
                print(f"{name:<28} {p['ap']:>7.4f} {p['auc']:>7.4f} {p['frac_pos']:>6.3f}")
    print(f"[anomaly] ghi {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
