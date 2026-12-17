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
# Dai luong bat bien-condition da do tren cap S (scratch/analyze_invariant.py):
# timing/tan so bat bien qua liftoff+sensor (|r|>0.9), waveform bien doi xac
# dinh. Danh gia tren patch-MEAN trace -> patch-mean latent.
INVARIANT_NAMES = ["t_peak", "t_centroid", "t_rise50", "spec_centroid",
                   "dom_freq", "decay_slope", "zcr"]
CONDITION_AXES = ["sensor", "waveform", "liftoff"]
DEFECT_WIN = 3  # cửa sổ (2*win+1)^2 pixel quanh mỗi probe cho mật độ defect


def patch_invariant_targets(x: torch.Tensor) -> np.ndarray:
    """7 dai luong invariant-condition tu patch-mean trace -> [B,7] float64.

    Mirror scratch/analyze_invariant.py::patch_quantities nhung giu dang
    numpy de dung chung ridge_r2. Moi patch [5,5,C] -> mean trace [C].
    """
    p = x.reshape(x.shape[0], 25, -1).double().mean(dim=1).numpy()  # [B,T]
    B, T = p.shape
    out = np.zeros((B, len(INVARIANT_NAMES)), dtype=np.float64)
    t = np.arange(T)
    for i in range(B):
        tr = p[i] - np.median(p[i])
        env = np.abs(tr)
        env_s = np.convolve(env, np.ones(5) / 5, mode="same")
        out[i, 0] = float(np.argmax(env_s))                     # t_peak
        out[i, 1] = float((t * env_s).sum() / (env_s.sum() + 1e-9))  # t_centroid
        pk = env_s.max()
        above = np.nonzero(env_s > 0.5 * pk)[0]
        out[i, 2] = float(above[0]) if len(above) else float(T)  # t_rise50
        sp = np.abs(np.fft.rfft(tr * np.hanning(T)))
        freqs = np.fft.rfftfreq(T)
        denom = sp.sum() + 1e-9
        out[i, 3] = float((freqs * sp).sum() / denom)           # spec_centroid
        out[i, 4] = float(freqs[np.argmax(sp)])                 # dom_freq
        ip = int(np.argmax(env_s))
        tail = env_s[ip:]
        tt = np.arange(len(tail))
        out[i, 5] = (float(np.polyfit(tt, np.log(tail + 1e-9), 1)[0])
                     if len(tail) > 4 and tail.sum() > 1e-9 else 0.0)
        out[i, 6] = float(len(np.nonzero(np.diff(np.sign(tr)))[0]) / T)  # zcr
    return out


def condition_residuals(y: np.ndarray, groups: list) -> np.ndarray:
    """y [M,K] -> y - mean(y | group) tính TRONG chính tập được truyền.

    Tách thành phần condition-level (hằng số theo condition cell) khỏi
    pattern không gian patch-level — phần sau mới là thông tin vật lý
    bất biến-condition mà latent nên chứa. Gọi riêng cho train/val vì
    condition group của val là unseen combo.
    """
    y = np.asarray(y, dtype=np.float64)
    res = y.copy()
    uniq = {}
    for i, g in enumerate(groups):
        uniq.setdefault(g, []).append(i)
    for idx in uniq.values():
        idx = np.asarray(idx)
        res[idx] -= y[idx].mean(axis=0)
    return res


def _cond_key(meta: dict):
    return (meta["specimen"], meta["sensor"], meta["waveform"], meta["liftoff"])


def load_defect_masks(repo_root: Path) -> dict:
    """Nạp GT mask binary theo specimen: {ten_specimen_lower: mask [H,W]}.

    Mask nằm trong repo (data/ground_truth/<ten>/*_gt_mask.npy), không phụ
    thuộc --data-dir vì TDMS trên Colab nằm trên Drive còn mask đã commit.
    """
    masks = {}
    gt = repo_root / "data" / "ground_truth"
    if not gt.is_dir():
        return masks
    for npy in sorted(gt.glob("*/*_gt_mask.npy")):
        specimen = npy.parent.name.lower()
        m = np.load(npy).astype(np.float64)
        masks[specimen] = (m > 0).astype(np.float64)
    return masks


def _window_sums(integ: np.ndarray, rr: np.ndarray, cc: np.ndarray, win: int,
                 H: int, W: int) -> np.ndarray:
    """Tổng mask trong cửa sổ (2*win+1)^2 quanh từng (rr,cc) qua integral image.

    Clip biên mô phỏng edge-pad của dataset (probe ngoài mép lấy pixel mép).
    """
    r0 = np.clip(rr - win, 0, H - 1)
    r1 = np.clip(rr + win + 1, 0, H)
    c0 = np.clip(cc - win, 0, W - 1)
    c1 = np.clip(cc + win + 1, 0, W)
    return (integ[r1, c1] - integ[r0, c1] - integ[r1, c0] + integ[r0, c0])


def defect_density_targets(ds, eff_indices, masks: dict, win: int = DEFECT_WIN):
    """Mật độ defect [N,25] cho từng probe của các patch eff_indices.

    Mỗi probe ứng với 1 pixel (r,c)+offset trong scan 270x270 của file A;
    specimen -> mask tương ứng. Patch không có mask -> hàng số 0.
    """
    n = len(eff_indices)
    out = np.zeros((n, 25), dtype=np.float64)
    covered = np.zeros(n, dtype=bool)
    # integral image cache theo specimen
    integ_cache = {}
    for i, eff in enumerate(eff_indices):
        eff = int(eff)
        pair_idx, coord_idx = divmod(eff, ds.coords_per_pair)
        r, c = ds.coords[coord_idx]
        scan_a = ds.directed_pairs[pair_idx][0]
        specimen = scan_a["meta"]["specimen"].lower()
        mask = masks.get(specimen)
        if mask is None:
            continue
        if specimen not in integ_cache:
            integ_cache[specimen] = np.pad(mask.cumsum(0).cumsum(1),
                                           ((1, 0), (1, 0)))
        integ = integ_cache[specimen]
        H, W = mask.shape
        rr = np.clip(r + ds.offsets[:, 0], 0, H - 1)
        cc = np.clip(c + ds.offsets[:, 1], 0, W - 1)
        sums = _window_sums(integ, rr, cc, win, H, W)
        area = (np.clip(rr + win + 1, 0, H) - np.clip(rr - win, 0, H - 1)) * \
               (np.clip(cc + win + 1, 0, W) - np.clip(cc - win, 0, W - 1))
        out[i] = sums / np.maximum(area, 1.0)
        covered[i] = True
    return out, covered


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


def evaluate(model, cfg, ds, fold, args, device, masks=None) -> dict:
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

    # --- residual decodability: latent -> (dai luong vat ly - mean theo
    # condition-group). Do "pattern khong gian" cua dai luong, phan duy nhat
    # la thong tin bat bien-condition; raw target hau het la hang so theo
    # condition cell (da do: val std ~ 0) nen R2 raw vo nghia.
    grp_tr = [_cond_key(m) for m in metas_tr]
    grp_va = [_cond_key(m) for m in metas_va]

    # probe-level amplitude residuals (3 target co san)
    y_res_tr = condition_residuals(
        y_tr, [g for g in grp_tr for _ in range(25)])
    y_res_va = condition_residuals(y_va, [g for g in grp_va for _ in range(25)])
    y_res_all = np.concatenate([y_res_tr, y_res_va])
    phys_res_r2 = ridge_r2(all_h, y_res_all, probe_tr, probe_va)
    # target constant tren val -> R2 vo nghia, danh dau None
    va_res_std = y_res_va.std(axis=0)
    phys_res_r2 = [None if (va_res_std[j] < 1e-8 or not np.isfinite(v))
                   else round(v, 4)
                   for j, v in enumerate(phys_res_r2)]

    # patch-level invariant residuals (7 target timing/tan so)
    yinv_tr = patch_invariant_targets(x_tr)
    yinv_va = patch_invariant_targets(x_va)
    yinv_res_tr = condition_residuals(yinv_tr, grp_tr)
    yinv_res_va = condition_residuals(yinv_va, grp_va)
    mu_z, sd_z = z_tr.mean(0), z_tr.std(0) + 1e-8
    Xtr = (z_tr - mu_z) / sd_z
    Xva = (z_va - mu_z) / sd_z
    inv_res_r2 = []
    inv_va_std = yinv_res_va.std(axis=0)
    for j in range(yinv_tr.shape[1]):
        if inv_va_std[j] < 1e-8:
            inv_res_r2.append(None)
            continue
        r = Ridge(alpha=1.0).fit(Xtr, yinv_res_tr[:, j])
        v = float(r.score(Xva, yinv_res_va[:, j]))
        inv_res_r2.append(round(v, 4) if np.isfinite(v) else None)

    # --- defect decodability (GT mask): mật độ defect per-probe + presence per-patch
    defect = {}
    if masks:
        ydef_tr, cov_tr = defect_density_targets(ds, tr_eff, masks)
        ydef_va, cov_va = defect_density_targets(ds, va_eff, masks)
        covered = np.concatenate([cov_tr, cov_va])
        if covered.sum() > 10 and ydef_tr.sum() + ydef_va.sum() > 0:
            ydef = np.concatenate(
                [ydef_tr.reshape(-1, 1), ydef_va.reshape(-1, 1)], axis=0)
            d_r2 = ridge_r2(all_h, ydef, probe_tr, probe_va)[0]
            # presence: patch có defect nếu bất kỳ probe nào density > 0
            p_tr = (ydef_tr > 0).any(axis=1)
            p_va = (ydef_va > 0).any(axis=1)
            if p_tr.sum() > 0 and p_va.sum() > 0 and len(np.unique(p_tr)) > 1:
                mu, sd = z_tr.mean(0), z_tr.std(0) + 1e-8
                clf = LogisticRegression(max_iter=2000).fit(
                    (z_tr - mu) / sd, p_tr.astype(int))
                defect["density_r2"] = round(float(d_r2), 4)
                defect["presence"] = {
                    "train_acc": float(clf.score((z_tr - mu) / sd, p_tr.astype(int))),
                    "val_acc": float(clf.score((z_va - mu) / sd, p_va.astype(int))),
                    "chance": float(max(p_tr.mean(), 1 - p_tr.mean())),
                    "frac_val_positive": float(p_va.mean()),
                }
            else:
                defect["density_r2"] = round(float(d_r2), 4)
                defect["presence"] = "degenerate (quá ít patch có defect)"
        defect["mask_coverage"] = {
            "train": float(cov_tr.mean()), "val": float(cov_va.mean())}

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
        "physical_resid_decodability_r2": dict(
            zip(PHYSICAL_NAMES, phys_res_r2)),
        "invariant_resid_decodability_r2": dict(zip(INVARIANT_NAMES, inv_res_r2)),
        "defect_decodability": defect,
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

    masks = load_defect_masks(REPO)
    if masks:
        print(f"[eval] defect masks: {sorted(masks)}", flush=True)

    results = {"ckpt": args.ckpt, "fold": args.fold, "seed": args.seed}
    model = CrossConditionJEPA(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    results["trained"] = evaluate(model, cfg, ds, fold, args, device, masks)
    print(json.dumps(results["trained"], indent=2, ensure_ascii=False), flush=True)

    if args.rnd:
        torch.manual_seed(args.seed)
        rnd_model = CrossConditionJEPA(cfg).to(device)
        results["rnd"] = evaluate(rnd_model, cfg, ds, fold, args, device, masks)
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
