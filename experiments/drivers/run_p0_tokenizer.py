"""Pha 0: cách ly tokenizer trước khi sàng lọc objective (PLAN.md mục 6, nhật ký 2026-12-16).

Năm biến thể token, cùng encoder ngẫu nhiên cố định (seed 999) ở hai mức đọc:
`raw` = token thô tại probe tâm (129 kênh), `randenc` = dense feature của
encoder chưa train. Không có training JEPA nào ở pha này — mục đích là đo trần
của tokenizer: thông tin nào đến được latent, và bất biến nào tokenizer đã tự
làm sẵn, trước khi đổ lỗi cho objective.

| Mã | Biến thể |
|---|---|
| V0 | hiện tại: nền median trong patch + chia ptp(b) + căn dấu |
| V1 | V0 bỏ căn dấu |
| V2 | nền = median góc toàn scan (đo từ chính scan) thay nền trong patch |
| V3 | V0 bỏ phép chia ptp(b) (phần dư thô) |
| V4 | z-score từng probe + căn dấu (không trừ nền) |
| V5 | ứng viên mới: căn dấu toàn scan từ waveform nền trung vị + căn pha (dịch thời gian theo trọng tâm năng lượng của nền về mẫu 64) + giữ 3 kênh tóm tắt nền (log ptp tuyệt đối, trọng tâm, trọng tâm phổ); phần dư theo nền median trong patch, không căn dấu từng patch |
| V6 | như V5 nhưng không căn pha (chỉ căn dấu + kênh nền) |

Đo cho mỗi biến thể x mức đọc: retrieval percentile cùng toạ độ xuyên condition
(cặp file train cùng specimen khác sensor, stride 16), condition probe trên
pixel sound, pin physical decodability (Ridge R² trên val), trần D3 (linear
probe defect, fit train stride 4, chấm val stride 2 bằng estimator).
Ngưỡng tuyệt đối không đặt ở pha này: mọi con số là phân phối tham chiếu.

    python experiments/drivers/run_p0_tokenizer.py
Output: experiments/rebuild/p0_tokenizer.json
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.linear_model import LogisticRegression, Ridge  # noqa: E402
from sklearn.metrics import r2_score  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import corner_median_ref_patch  # noqa: E402
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402
from src.data.split import extract_file_metadata, leave_one_cell_out, split_by_k  # noqa: E402
from src.data.topologies import get_spatial_topology_offsets  # noqa: E402
from src.evaluation.estimator import evaluate_scan  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402

GT_DIRS = {"Corrosion": "corrosion", "Rivet_v1": "rivet_v1", "Rivet_v2": "rivet_v2"}
OUT_DIR = ROOT / "experiments" / "rebuild"
EPS = 1e-6
VARIANTS = ("V0", "V1", "V5", "V6")


def log(m):
    print(f"[p0] {m}", flush=True)


def gt_mask(specimen):
    folder = GT_DIRS[specimen]
    return np.load(ROOT / "data" / "ground_truth" / folder / f"{folder}_gt_mask.npy")


def grid_coords(shape, stride):
    rr, cc = np.meshgrid(np.arange(0, shape[0], stride), np.arange(0, shape[1], stride), indexing="ij")
    return np.stack([rr.reshape(-1), cc.reshape(-1)], axis=1)


def patches_for(cscan, coords, star_radii):
    offsets = get_spatial_topology_offsets("concentric_star", tuple(star_radii), 5)
    pad = int(np.max(np.abs(offsets))) or 1
    padded = np.pad(cscan, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    rr = coords[:, 0:1] + pad + offsets[None, :, 0]
    cc = coords[:, 1:2] + pad + offsets[None, :, 1]
    return padded[rr, cc]  # [N, 25, C]


def ptp_t(x):
    return x.amax(-1, keepdim=True) - x.amin(-1, keepdim=True)


def sign_align(residual):
    centre = residual[:, 0:1, :]
    peak_idx = torch.argmax(torch.abs(centre), dim=-1, keepdim=True)
    peak_val = torch.gather(centre, -1, peak_idx)
    sign = torch.where(peak_val >= 0, torch.ones_like(peak_val), -torch.ones_like(peak_val))
    return residual * sign


def variant_features(variant, patches, global_bg=None, canon=None):
    """patches [N,25,C] torch float32 -> token features [N,25,Dv].

    V5/V6 cần `canon`: dict của scan hiện tại gồm bg (waveform nền đã căn dấu,
    và với V5 đã căn pha), sign, shift, summary [3] (log ptp nền tuyệt đối,
    trọng tâm năng lượng trước căn /128, trọng tâm phổ nền). Mọi lượng đều đo
    từ chính scan (median trên mọi pixel, defect chiếm <3% nên median bền),
    không dùng nhãn hay metadata.
    """
    P = patches.float()
    if variant in ("V5", "V6"):
        bg_canon = canon["bg"].reshape(1, 1, -1)
        scale = ptp_t(bg_canon).clamp_min(EPS)
        Pc = P * float(canon["sign"])
        if variant == "V5":
            Pc = torch.roll(Pc, shifts=int(canon["shift"]), dims=-1)
        bg_patch = torch.median(Pc, dim=1, keepdim=True).values
        residual = (Pc - bg_patch) / scale
        logamp = torch.log(ptp_t(Pc) / scale + EPS)
        summary = canon["summary"].reshape(1, 1, -1).expand(P.shape[0], P.shape[1], -1)
        return torch.cat([residual, logamp, summary], dim=-1)

    bg_patch = torch.median(P, dim=1, keepdim=True).values
    if variant == "V4":
        mean = P.mean(-1, keepdim=True)
        std = P.std(-1, keepdim=True, correction=0) + EPS
        wave = sign_align((P - mean) / std)
        logamp = torch.log(ptp_t(P) / ptp_t(bg_patch).clamp_min(EPS) + EPS)
        return torch.cat([wave, logamp], dim=-1)

    bg = global_bg if variant == "V2" else bg_patch
    if bg.ndim == 2:
        bg = bg.reshape(1, 1, -1)
    scale = ptp_t(bg).clamp_min(EPS)
    residual = P - bg
    if variant != "V3":
        residual = residual / scale
    if variant != "V1":  # V1 = bỏ căn dấu
        residual = sign_align(residual)
    logamp = torch.log(ptp_t(P) / scale + EPS)
    return torch.cat([residual, logamp], dim=-1)


def physical_targets(patches):
    """Lượng vật lý tính độc lập với biến thể token: (logamp_tâm, log_năng_lượng_dư_tâm, log_ptp_tâm)."""
    P = patches.astype(np.float32)
    b = np.median(P, axis=1, keepdims=True)
    ptp = lambda a: a.max(-1) - a.min(-1)  # noqa: E731
    centre = P[:, 0, :]
    logamp = np.log(ptp(centre) / np.maximum(ptp(b[:, 0, :]), EPS) + EPS)
    log_resid = np.log(np.mean((centre - b[:, 0, :]) ** 2, axis=-1) + EPS)
    log_ptp = np.log(ptp(centre) + EPS)
    return np.stack([logamp, log_resid, log_ptp], axis=1)


class VariantEncoder:
    """Encoder ngẫu nhiên cố định: input_proj + pos + ContextEncoder của một JEPA seed 999."""

    def __init__(self, cfg):
        torch.manual_seed(999)
        self.model = CrossConditionJEPA(cfg)
        self.model.eval()
        self.tok = self.model.tokenizer
        self.cfg = cfg

    def encode_patches(self, feats, batch=4096, proj=None):
        """feats [N,25,Dv] torch -> z128 + h_center64 (numpy). `proj` cho biến thể lệch 129 kênh."""
        device = next(self.model.parameters()).device
        proj = self.tok.input_proj if proj is None else proj
        coords = self.tok.norm_coords.to(device)
        pos = self.tok.pos_mlp(coords)
        zs, hs = [], []
        with torch.no_grad():
            for s in range(0, len(feats), batch):
                f = feats[s:s + batch].to(device)
                tokens = self.tok.norm(proj(f))
                h = self.model.context_encoder(tokens, pos.expand(len(f), -1, -1))
                z = torch.cat([h[:, 0], h[:, 0] - h[:, 1:].mean(1)], dim=-1)
                zs.append(z.cpu().numpy()); hs.append(h[:, 0].cpu().numpy())
        return np.concatenate(zs), np.concatenate(hs)


def scan_canon(cscan):
    """Chuẩn hoá cấp scan đo từ chính scan: median waveform trên mọi pixel (stride 3).

    Trả dict gồm bg đã căn dấu (và bản đã căn pha cho V5), dấu, độ dịch,
    và 3 kênh tóm tắt nền. Căn dấu theo đỉnh trội của waveform nền; căn pha
    theo trọng tâm năng lượng |bg| về mẫu 64.
    """
    sub = cscan[::3, ::3].reshape(-1, cscan.shape[-1]).astype(np.float32)
    bg_raw = np.median(sub, axis=0)
    peak_val = bg_raw[np.argmax(np.abs(bg_raw))]
    sign = 1.0 if peak_val >= 0 else -1.0
    weights = np.abs(bg_raw)
    centroid = float((np.arange(len(bg_raw)) * weights).sum() / max(weights.sum(), EPS))
    shift = int(round(64 - centroid))
    mag = np.abs(np.fft.rfft(bg_raw - bg_raw.mean()))
    freqs = np.linspace(0, 1, len(mag))
    spec_centroid = float((freqs * mag).sum() / max(mag.sum(), EPS))
    bg_signed = bg_raw * sign
    summary = torch.tensor([
        float(np.log(float(bg_raw.max() - bg_raw.min()) + EPS)),
        centroid / float(len(bg_raw)),
        spec_centroid,
    ], dtype=torch.float32)
    return {
        "sign": sign, "shift": shift, "summary": summary,
        "bg_signed": torch.from_numpy(bg_signed.astype(np.float32)),
        "bg_shifted": torch.from_numpy(np.roll(bg_signed, shift).astype(np.float32)),
    }


def retrieval_metrics(fa, fb):
    """fa/fb [N,D] cùng lưới toạ độ: percentile rank của cặp đúng + top1/top5."""
    na = fa / np.linalg.norm(fa, axis=1, keepdims=True).clip(min=1e-9)
    nb = fb / np.linalg.norm(fb, axis=1, keepdims=True).clip(min=1e-9)
    sim = na @ nb.T
    true_sim = np.diag(sim)
    rank = (sim > true_sim[:, None]).sum(1)  # 0 = đúng đứng đầu
    n = len(fa)
    return {
        "mean_percentile": float(np.mean(1.0 - rank / n)),
        "median_percentile": float(np.median(1.0 - rank / n)),
        "top1": float(np.mean(rank == 0)),
        "top5": float(np.mean(rank < 5)),
        "chance_top1": float(1.0 / n),
    }


def main():
    ap = argparse.ArgumentParser(description="Phase 0 tokenizer isolation")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--stride-fit", type=int, default=4)
    ap.add_argument("--stride-eval", type=int, default=2)
    args = ap.parse_args()
    started = time.time()
    device = torch.device(args.device)
    cfg = CrossConditionConfig()

    files = sorted(glob.glob(str(ROOT / "data" / "**" / "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    split = split_by_k(files)
    fold = leave_one_cell_out(split["source_pool"])[args.fold]
    train_files, val_files = list(fold["train"]), list(fold["val"])
    gt_by = {s: gt_mask(s) for s in GT_DIRS}
    cscans, global_bg = {}, {}
    for p in train_files + val_files:
        cscans[p] = load_canonical_cscan_from_tdms(file_path=p, apply_transforms=True)
        ref = corner_median_ref_patch(cscans[p])  # [5,5,C]
        global_bg[p] = torch.from_numpy(np.median(ref.reshape(-1, ref.shape[-1]), axis=0).astype(np.float32))
    log(f"loaded {len(cscans)} cscans")
    canon_by_file = {p: scan_canon(cscans[p]) for p in cscans}

    # Cặp retrieval: cùng specimen, khác sensor (file train đầu tiên theo sensor)
    by_spec: dict[str, list] = {}
    for p in train_files:
        by_spec.setdefault(extract_file_metadata(p)["specimen"], []).append(p)
    retr_pair = None
    for spec, paths in sorted(by_spec.items()):
        by_sensor = {}
        for p in paths:
            by_sensor.setdefault(extract_file_metadata(p)["sensor"], p)
        if len(by_sensor) >= 2:
            retr_pair = list(by_sensor.values())[:2]
            break
    retr_coords = grid_coords(cscans[retr_pair[0]].shape, 16)
    log(f"retrieval pair: {[Path(p).name for p in retr_pair]} n={len(retr_coords)}")

    encoder = VariantEncoder(cfg)
    encoder.model.to(device)

    proj_by_variant = {}

    def feats_for_file(p, coords, variant, level):
        patches = patches_for(cscans[p], coords, cfg.star_radii)
        pt = torch.from_numpy(np.ascontiguousarray(patches))
        gbg = global_bg[p].to(device) if variant == "V2" else None
        canon = None
        if variant in ("V5", "V6"):
            sc = canon_by_file[p]
            canon = {
                "bg": (sc["bg_shifted"] if variant == "V5" else sc["bg_signed"]).to(device),
                "sign": sc["sign"], "shift": sc["shift"], "summary": sc["summary"].to(device),
            }
        outs = []
        for s in range(0, len(pt), 8192):
            outs.append(variant_features(variant, pt[s:s + 8192].to(device), gbg, canon))
        feats = torch.cat(outs)
        if level == "raw":
            return feats[:, 0, :].cpu().numpy()
        proj = None
        if feats.shape[-1] != 129:
            if variant not in proj_by_variant:
                torch.manual_seed(999)
                proj_by_variant[variant] = torch.nn.Linear(feats.shape[-1], cfg.embed_dim).to(device)
            proj = proj_by_variant[variant]
        z, _h = encoder.encode_patches(feats, proj=proj)
        return z

    results = {}
    rng = np.random.default_rng(0)
    for variant in VARIANTS:
        for level in ("raw", "randenc"):
            t0 = time.time()
            Xtr, ytr, mtr, atr = [], [], [], []
            for p in train_files:
                meta = extract_file_metadata(p)
                coords = grid_coords(cscans[p].shape, args.stride_fit)
                Xtr.append(feats_for_file(p, coords, variant, level))
                ytr.append(gt_by[meta["specimen"]][coords[:, 0], coords[:, 1]])
                atr.append(physical_targets(patches_for(cscans[p], coords, cfg.star_radii)))
                mtr.extend([meta] * len(coords))
            Xtr = np.concatenate(Xtr); ytr = np.concatenate(ytr)
            atr = np.concatenate(atr)
            Xva, yva, ava, mva = [], [], [], []
            for p in val_files:
                meta = extract_file_metadata(p)
                coords = grid_coords(cscans[p].shape, args.stride_fit)
                Xva.append(feats_for_file(p, coords, variant, level))
                yva.append(gt_by[meta["specimen"]][coords[:, 0], coords[:, 1]])
                ava.append(physical_targets(patches_for(cscans[p], coords, cfg.star_radii)))
                mva.extend([meta] * len(coords))
            Xva = np.concatenate(Xva); yva = np.concatenate(yva); ava = np.concatenate(ava)

            scaler = StandardScaler().fit(Xtr)
            r2s = []
            for j in range(atr.shape[1]):
                r = Ridge(alpha=1.0).fit(scaler.transform(Xtr), atr[:, j])
                r2s.append(float(r2_score(ava[:, j], r.predict(scaler.transform(Xva)))))
            snd_tr = np.where(ytr == 0)[0]; snd_va = np.where(yva == 0)[0]
            if len(snd_tr) > 40000:
                snd_tr = rng.choice(snd_tr, 40000, replace=False)
            cond_acc = {}
            for axis in ("sensor", "waveform", "liftoff"):
                clf = LogisticRegression(max_iter=1000, C=1.0)
                clf.fit(scaler.transform(Xtr[snd_tr]), np.array([m[axis] for m in mtr])[snd_tr])
                cond_acc[axis] = float(clf.score(scaler.transform(Xva[snd_va]),
                                                 np.array([m[axis] for m in mva])[snd_va]))

            probe = LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")
            probe.fit(scaler.transform(Xtr), (ytr == 1).astype(int))
            thr = float(np.quantile(probe.predict_proba(scaler.transform(Xtr[ytr == 0]))[:, 1], 0.95))
            d3 = []
            for p in val_files:
                meta = extract_file_metadata(p)
                coords = grid_coords(cscans[p].shape, args.stride_eval)
                X = feats_for_file(p, coords, variant, level)
                gt_sub = gt_by[meta["specimen"]][coords[:, 0], coords[:, 1]].reshape(
                    int(math.ceil(cscans[p].shape[0] / args.stride_eval)),
                    int(math.ceil(cscans[p].shape[1] / args.stride_eval)))
                smap = probe.predict_proba(scaler.transform(X))[:, 1].reshape(gt_sub.shape)
                d3.append(evaluate_scan(smap, gt_sub, thr, scan_id=Path(p).name,
                                        specimen=meta["specimen"], method=f"{variant}:{level}:D3",
                                        k=0, axes=f"fold{args.fold}"))

            fa = feats_for_file(retr_pair[0], retr_coords, variant, level)
            fb = feats_for_file(retr_pair[1], retr_coords, variant, level)
            retr = retrieval_metrics(fa, fb)

            key = f"{variant}:{level}"
            results[key] = {
                "physical_r2_val": {"logamp": r2s[0], "log_resid_energy": r2s[1], "log_ptp": r2s[2]},
                "condition_probe_acc": cond_acc,
                "retrieval": retr,
                "D3_ap_mean": float(np.mean([r.ap for r in d3 if r.ap is not None])),
                "D3_auc_mean": float(np.mean([r.auc for r in d3 if r.auc is not None])),
                "seconds": round(time.time() - t0, 1),
            }
            log(f"{key}: retr_pr={retr['mean_percentile']:.3f} top1={retr['top1']:.3f} "
                f"cond={ {k: round(v,2) for k,v in cond_acc.items()} } "
                f"R2={[round(x,2) for x in r2s]} D3_AP={results[key]['D3_ap_mean']:.4f}")

    out = {"fold": args.fold, "device": args.device, "elapsed_sec": round(time.time() - started, 1),
           "retrieval_pair": [Path(p).name for p in retr_pair], "results": results}
    path = OUT_DIR / f"p0_tokenizer_fold{args.fold}.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    log(f"đã ghi {path} sau {out['elapsed_sec']}s")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
