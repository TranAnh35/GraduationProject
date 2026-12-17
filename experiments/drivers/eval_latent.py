"""eval_latent.py — chấm latent theo spec docs/DESIGN.md mục 6 (lớp 1c + lớp 2).

Chạy trên một LOCO fold của source_pool:

- held-out `pred_loss` (6.1c): cặp S có a ∈ file train, b ∈ file val cùng
  specimen, cùng toạ độ — đo alignment có khái quát sang condition chưa thấy.
- Physical decodability (6.2): ridge `z ->` 3 lượng vật lý tính từ chính patch
  (log biên độ tương đối nền, log năng lượng phần dư, log biên độ đỉnh);
  fit trên train, đo R² trên val.
- Condition decodability (6.2): logistic probe đoán sensor/waveform/liftoff từ
  patch-mean latent — mặt trái, phải đọc cùng chiều với physical.
- Effective rank (6.2): participation ratio phổ latent patch-mean.
- Cross-condition retrieval (6.2): percentile rank cosine của cặp true
  (train, val) cùng toạ độ trong tập candidate — 50 = chance.
- Sanity: std giữa probe trong patch / giữa patch (collapse check).

`--rnd` chạy lại toàn bộ trên encoder khởi tạo ngẫu nhiên cùng config —
cổng tương đối bắt buộc của spec (trained phải thắng RND cùng tokenizer).

Mọi đại lượng đều tất định theo `--seed`; kết quả ghi JSON vào --out-dir.
"""

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.data.split import leave_one_cell_out, split_by_k  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402

EPS = 1e-6
PHYSICAL_NAMES = ["log_amp_rel_bg", "log_resid_energy", "log_peak_rel_bg"]
CONDITION_AXES = ["sensor", "waveform", "liftoff"]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Latent diagnostics theo DESIGN.md mục 6")
    p.add_argument("--ckpt", required=True, help="checkpoint.pt của run cần chấm")
    p.add_argument("--fold", type=int, default=0, help="LOCO fold 0..7")
    p.add_argument("--n-patches", type=int, default=384, help="số patch mỗi phía train/val")
    p.add_argument("--n-pairs", type=int, default=256, help="số cặp crossing cho retrieval/pred_loss")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rnd", action="store_true", help="chấm thêm encoder ngẫu nhiên cùng config")
    p.add_argument("--data-dir", default="data")
    p.add_argument("--out-dir", default=None)
    return p.parse_args(argv)


def probe_physical_targets(x: torch.Tensor) -> torch.Tensor:
    """3 lượng vật lý per-probe từ patch thô [B,5,5,C] -> [B,25,3] (float64)."""
    B = x.shape[0]
    xf = x.reshape(B, 25, -1).double()                    # [B,25,T]
    b = xf.median(dim=1, keepdim=True).values             # [B,1,T] nền patch
    ptp_b = (b.amax(-1) - b.amin(-1)).clamp_min(EPS)      # [B,1]
    ptp_p = (xf.amax(-1) - xf.amin(-1)).clamp_min(EPS)    # [B,25]
    log_amp = torch.log(ptp_p / ptp_b + EPS)
    resid_e = ((xf - b) ** 2).mean(-1) / (b ** 2).mean(-1).clamp_min(EPS)
    log_resid = torch.log(resid_e + EPS)
    peak = xf.abs().amax(-1)
    log_peak = torch.log(peak / ptp_b + EPS)
    return torch.stack([log_amp, log_resid, log_peak], dim=-1)  # [B,25,3]


def encode_patches(model, patches: torch.Tensor, device, bs: int) -> torch.Tensor:
    """Latent mọi probe [N,25,D] của context encoder (eval mode, no_grad)."""
    outs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(patches), bs):
            outs.append(model.encode_all(patches[i : i + bs].to(device)).float().cpu())
    return torch.cat(outs)


def sample_patch_indices(ds, pair_indices, coords_per_pair, rng, n):
    """Chọn n eff_idx ngẫu nhiên trong các cặp đã lọc (mỗi cặp 1 toạ độ ngẫu nhiên)."""
    eff = []
    for _ in range(n):
        pi = pair_indices[rng.randint(len(pair_indices))]
        ci = int(rng.randint(coords_per_pair))
        eff.append(int(pi) * coords_per_pair + ci)
    return np.array(eff, dtype=np.int64)


def ridge_r2(h_flat: np.ndarray, y_flat: np.ndarray, tr: np.ndarray, va: np.ndarray):
    """Ridge chuẩn hoá feature theo train -> R² trên val, cho từng target."""
    mu, sd = h_flat[tr].mean(0), h_flat[tr].std(0) + 1e-8
    Xtr = (h_flat[tr] - mu) / sd
    Xva = (h_flat[va] - mu) / sd
    out = []
    for j in range(y_flat.shape[1]):
        r = Ridge(alpha=1.0).fit(Xtr, y_flat[tr, j])
        out.append(float(r.score(Xva, y_flat[va, j])))
    return out


def participation_ratio(z: np.ndarray) -> float:
    """Effective rank = (Σσ)² / Σσ² trên latent đã center."""
    zc = z - z.mean(0, keepdims=True)
    s = np.linalg.svd(zc, compute_uv=False)
    return float((s.sum() ** 2) / (s ** 2).sum())


def retrieval_percentile(z_a: np.ndarray, z_b: np.ndarray) -> dict:
    """Percentile rank cosine của cặp true trong candidate set (50 = chance)."""
    za = z_a / (np.linalg.norm(z_a, axis=1, keepdims=True) + 1e-12)
    zb = z_b / (np.linalg.norm(z_b, axis=1, keepdims=True) + 1e-12)
    sim = za @ zb.T                                     # [N,N]
    true = np.diag(sim)
    ranks = []
    for i in range(len(z_a)):
        others = np.delete(sim[i], i)
        ranks.append(float((others < true[i]).mean() * 100.0))
    ranks = np.array(ranks)
    return {"median_pct": float(np.median(ranks)), "mean_pct": float(ranks.mean()),
            "p10": float(np.percentile(ranks, 10)), "p90": float(np.percentile(ranks, 90))}


def evaluate(model, cfg, ds, fold, args, device) -> dict:
    rng = np.random.RandomState(args.seed)
    train_set = set(fold["train"])
    val_set = set(fold["val"])

    # pair indices theo phía file_a
    pair_file_a = [sa["file_path"] for sa, _sb in ds.directed_pairs]
    tr_pair_idx = [i for i, f in enumerate(pair_file_a) if f in train_set]
    va_pair_idx = [i for i, f in enumerate(pair_file_a) if f in val_set]
    # crossing: file_a train -> file_b val (cùng specimen do dataset đã lọc)
    cross = [i for i, (sa, sb) in enumerate(ds.directed_pairs)
             if sa["file_path"] in train_set and sb["file_path"] in val_set]

    # --- patches cho chẩn đoán latent
    tr_eff = sample_patch_indices(ds, tr_pair_idx, ds.coords_per_pair, rng, args.n_patches)
    va_eff = sample_patch_indices(ds, va_pair_idx, ds.coords_per_pair, rng, args.n_patches)
    x_tr = torch.stack([ds[int(i)]["x_a"] for i in tr_eff])
    x_va = torch.stack([ds[int(i)]["x_a"] for i in va_eff])
    metas_tr = [ds.directed_pairs[int(i) // ds.coords_per_pair][0]["meta"] for i in tr_eff]
    metas_va = [ds.directed_pairs[int(i) // ds.coords_per_pair][0]["meta"] for i in va_eff]

    h_tr = encode_patches(model, x_tr, device, args.batch_size)   # [N,25,D]
    h_va = encode_patches(model, x_va, device, args.batch_size)
    z_tr, z_va = h_tr.mean(1).numpy(), h_va.mean(1).numpy()       # patch-mean [N,D]

    # --- physical decodability: flatten probe latents, fit trên train đo val
    y_tr = probe_physical_targets(x_tr).reshape(len(x_tr) * 25, 3).numpy()
    y_va = probe_physical_targets(x_va).reshape(len(x_va) * 25, 3).numpy()
    h_tr_f = h_tr.reshape(len(h_tr) * 25, -1).numpy()
    h_va_f = h_va.reshape(len(h_va) * 25, -1).numpy()
    # fit trên train probe, đo trên val probe
    all_h = np.concatenate([h_tr_f, h_va_f])
    all_y = np.concatenate([y_tr, y_va])
    probe_tr = np.arange(len(y_tr))
    probe_va = np.arange(len(y_tr), len(y_tr) + len(y_va))
    phys_r2 = ridge_r2(all_h, all_y, probe_tr, probe_va)

    # --- condition decodability trên patch-mean
    cond = {}
    for axis in CONDITION_AXES:
        ytr = np.array([m[axis] for m in metas_tr])
        yva = np.array([m[axis] for m in metas_va])
        mu, sd = z_tr.mean(0), z_tr.std(0) + 1e-8
        clf = LogisticRegression(max_iter=2000).fit((z_tr - mu) / sd, ytr)
        cond[axis] = {
            "train_acc": float(clf.score((z_tr - mu) / sd, ytr)),
            "val_acc": float(clf.score((z_va - mu) / sd, yva)),
            "chance": float(max(np.mean(ytr == c) for c in np.unique(ytr))),
        }

    # --- effective rank + collapse sanity (train latents)
    eff_rank = participation_ratio(z_tr)
    within = float(h_tr.std(dim=1).mean())
    across = float(z_tr.std(axis=0).mean()) if z_tr.shape[0] > 1 else 0.0

    # --- cross-condition retrieval + held-out pred_loss trên cặp crossing
    n_pairs = min(args.n_pairs, len(cross))
    sel = rng.choice(len(cross), size=n_pairs, replace=False)
    xs_a, xs_b = [], []
    for k in sel:
        pi = cross[int(k)]
        ci = int(rng.randint(ds.coords_per_pair))
        item = ds[int(pi) * ds.coords_per_pair + ci]
        xs_a.append(item["x_a"])
        xs_b.append(item["x_b"])
    xa = torch.stack(xs_a)
    xb = torch.stack(xs_b)
    ha = encode_patches(model, xa, device, args.batch_size).mean(1).numpy()
    hb = encode_patches(model, xb, device, args.batch_size).mean(1).numpy()
    ret = retrieval_percentile(ha, hb)

    model.eval()
    with torch.no_grad():
        losses = []
        for i in range(0, len(xa), args.batch_size):
            out = model(xa[i : i + args.batch_size].to(device),
                        xb[i : i + args.batch_size].to(device))
            losses.append(float(out["pred_loss"].cpu()))
    heldout_pred = float(np.mean(losses))

    return {
        "n_train_patches": len(x_tr), "n_val_patches": len(x_va),
        "n_cross_pairs": n_pairs,
        "physical_decodability_r2": dict(zip(PHYSICAL_NAMES, [round(v, 4) for v in phys_r2])),
        "physical_decodability_r2_mean": round(float(np.mean(phys_r2)), 4),
        "condition_decodability": cond,
        "effective_rank_patch_mean": round(eff_rank, 2),
        "latent_std_within_patch": round(within, 4),
        "latent_std_across_patches": round(across, 4),
        "cross_condition_retrieval": {k: round(v, 2) for k, v in ret.items()},
        "heldout_pred_loss": round(heldout_pred, 4),
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    pool = split_by_k(files)["source_pool"]
    fold = leave_one_cell_out(pool)[args.fold]

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = CrossConditionConfig(**{
        k: v for k, v in ckpt["config"].items()
        if k in CrossConditionConfig.__dataclass_fields__})

    print(f"[eval] fold={args.fold} train={len(fold['train'])} val={len(fold['val'])} "
          f"device={device}", flush=True)
    ds = PairedPECTDataset(
        file_paths=pool, grid_stride=cfg.grid_stride, samples_per_epoch=None,
        num_partitions=1, star_radii=tuple(cfg.star_radii), seed=args.seed,
        allowed_file_pairs=None)

    results = {"ckpt": args.ckpt, "fold": args.fold, "seed": args.seed}
    model = CrossConditionJEPA(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    results["trained"] = evaluate(model, cfg, ds, fold, args, device)
    print(json.dumps(results["trained"], indent=2, ensure_ascii=False), flush=True)

    if args.rnd:
        torch.manual_seed(args.seed)
        rnd_model = CrossConditionJEPA(cfg).to(device)
        results["rnd"] = evaluate(rnd_model, cfg, ds, fold, args, device)
        print(json.dumps(results["rnd"], indent=2, ensure_ascii=False), flush=True)

    out_dir = args.out_dir or os.path.join(
        "experiments", "rebuild", "eval", f"fold{args.fold}_{Path(args.ckpt).parent.name}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "latent_diag.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[eval] ghi {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
