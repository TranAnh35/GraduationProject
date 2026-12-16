"""Chẩn đoán động lực huấn luyện ở lớp 1 (PLAN.md mục 6.1) — trước khi sửa objective.

Train lại A0/A1/A1_const trên fold 0 trong 12 epoch, mỗi epoch đo thêm trên các
cặp held-out cố định (file val × file train cùng specimen, toạ độ stride 16):
`heldout_pred_loss` của chính model đang train. Cộng với `grad_norm` và
`ema_drift` từ trainer, driver này trả lời: pred_loss tăng là do target EMA trôi,
do VICReg kéo, hay do held-out không bao giờ giảm dù train giảm.

    python experiments/drivers/diagnose_training.py
    python experiments/drivers/diagnose_training.py --only A1 --epochs 12

Output: `experiments/rebuild/diag_training.json` + bảng in ra console.
Checkpoint của từng arm nằm ở `experiments/rebuild/diag_runs/<arm>/`.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.configs.config import arm_config  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.data.pairs import build_pairs, pairs_to_file_tuples  # noqa: E402
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402
from src.data.split import extract_file_metadata, leave_one_cell_out, split_by_k  # noqa: E402
from src.data.topologies import get_spatial_topology_offsets  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402
from src.pipeline.trainer import RebuildTrainer  # noqa: E402

OUT_DIR = ROOT / "experiments" / "rebuild"
SPECS = {
    "A0": dict(arm="A0"),
    "A1": dict(arm="A1"),
    "A1_const": dict(arm="A1", control="const"),
    "A2": dict(arm="A2"),
    "C0": dict(arm="C0"),
    "C1": dict(arm="C1"),
}


def patches_for(cscan, coords, star_radii):
    offsets = get_spatial_topology_offsets("concentric_star", tuple(star_radii), 5)
    pad = int(np.max(np.abs(offsets))) or 1
    padded = np.pad(cscan, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    rr = coords[:, 0:1] + pad + offsets[None, :, 0]
    cc = coords[:, 1:2] + pad + offsets[None, :, 1]
    return padded[rr, cc]


def grid(shape, stride):
    rr, cc = np.meshgrid(np.arange(0, shape[0], stride), np.arange(0, shape[1], stride), indexing="ij")
    return np.stack([rr.reshape(-1), cc.reshape(-1)], axis=1)


def make_heldout_eval(cscans, pairs, star_radii, device, stride=16, batch=1024):
    """eval_fn(model) -> pred_loss trung bình trên các cặp held-out cố định."""
    coords = grid(next(iter(cscans.values())).shape, stride)

    def eval_fn(model):
        losses = []
        with torch.no_grad():
            for pa, pb in pairs:
                xa_all = patches_for(cscans[pa], coords, star_radii)
                xb_all = patches_for(cscans[pb], coords, star_radii)
                for s in range(0, len(coords), batch):
                    xa = torch.from_numpy(np.ascontiguousarray(
                        xa_all[s:s + batch].reshape(-1, 5, 5, xa_all.shape[-1]))).to(device)
                    xb = torch.from_numpy(np.ascontiguousarray(
                        xb_all[s:s + batch].reshape(-1, 5, 5, xb_all.shape[-1]))).to(device)
                    # Luôn đo theo target thật kể cả khi arm đang chạy control:
                    # held-out phải so sánh được giữa các arm.
                    out = model(xa, xb, control="real")
                    losses.append(float(out["pred_loss"].detach().cpu()))
        return float(np.mean(losses))

    return eval_fn


def main():
    ap = argparse.ArgumentParser(description="Diagnose training dynamics (layer 1)")
    ap.add_argument("--only", default="A0,A1,A1_const")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    started = time.time()

    files = sorted(glob.glob(str(ROOT / "data" / "**" / "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    split = split_by_k(files)
    fold = leave_one_cell_out(split["source_pool"])[args.fold]
    train_files, val_files = list(fold["train"]), list(fold["val"])
    pairs_all = build_pairs(split["source_pool"])
    allowed = pairs_to_file_tuples([p for p in pairs_all if p["family"] == "S"
                                    and p["a"] in train_files and p["b"] in train_files])

    cscans = {}
    for p in train_files + val_files:
        cscans[p] = load_canonical_cscan_from_tdms(file_path=p, apply_transforms=True)
    heldout_pairs = [(v, t) for v in val_files for t in train_files
                     if extract_file_metadata(v)["specimen"] == extract_file_metadata(t)["specimen"]]
    print(f"[diag] held-out pairs (val x train cùng specimen): {len(heldout_pairs)}", flush=True)
    eval_fn = make_heldout_eval(cscans, heldout_pairs, (2, 4, 7), device)

    dataset = PairedPECTDataset(file_paths=train_files, grid_stride=4, num_partitions=10,
                                star_radii=(2, 4, 7), seed=args.seed,
                                allowed_file_pairs=allowed)

    results = {}
    for label in args.only.split(","):
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        cfg = arm_config(seed=args.seed, epochs=args.epochs, **SPECS[label])
        model = CrossConditionJEPA(cfg)
        trainer = RebuildTrainer(model, cfg, device=device)
        # Đo held-out ở epoch 0 (trước train) làm mốc
        model.eval()
        h0 = eval_fn(model)
        model.train()
        print(f"[diag] {label} heldout_pred@epoch0 = {h0:.4f}", flush=True)
        result = trainer.train(dataset, out_dir=str(OUT_DIR / "diag_runs" / f"{label}_fold{args.fold}"),
                               epochs=args.epochs, eval_fn=eval_fn)
        results[label] = {"heldout_epoch0": h0, "history": result["history"]}
        h = result["history"]
        print(f"[diag] {label}: train_pred {h['pred_loss'][0]:.4f}->{h['pred_loss'][-1]:.4f} "
              f"heldout {h0:.4f}->{h['heldout_pred_loss'][-1]:.4f} "
              f"grad_last={h['grad_norm'][-1]:.3f} ema_drift_last={h['ema_drift'][-1]:.4f}", flush=True)

    out = {"arms": results, "elapsed_sec": round(time.time() - started, 1),
           "fold": args.fold, "epochs": args.epochs, "seed": args.seed,
           "heldout_pairs": [[Path(a).name, Path(b).name] for a, b in heldout_pairs]}
    path = OUT_DIR / "diag_training.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    print(f"[diag] đã ghi {path} sau {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
