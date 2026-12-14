"""Rectangle-loss training ablation on the real model (paired comparison).

Trains CrossConditionJEPA (blind predictor, linear_bgres tokenizer) with:
  L_total = L_pair (existing JEPA total: prediction + VICReg on
            specimen-anchored pairs) + lambda_rect * L_rect

L_rect: for factorial rectangles (c1,c2) x (p1,p2) at a shared spatial
coordinate, the pooled context-encoder latent z(c,p) must satisfy the
composition identity z(c2,p2) - z(c1,p2) - z(c2,p1) + z(c1,p1) = 0
(Theorems: rectangle_residual_eq, rectLoss4_eq_zero_iff_additive).

Batches (pairs + rectangles) are pre-generated from one seed and reused
identically across lambda values, so the comparison is paired.

Usage:
  python experiments/drivers/run_rect_training.py --lam 0 --out experiments/restart/rect_lam0.pt
  python experiments/drivers/run_rect_training.py --lam 1 --out experiments/restart/rect_lam1.pt
Then evaluate with run_restart_eval.py --tokenizer_arch linear_bgres.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import corner_median_ref_patch  # noqa: E402
from src.data.preprocessing import load_canonical_cscan_from_tdms  # noqa: E402
from src.data.split import extract_file_metadata, get_canonical_train_val_test_splits  # noqa: E402
from src.data.topologies import get_spatial_topology_offsets  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokenizer_arch", default="linear_bgres")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    all_files = sorted(str(p) for p in (REPO / "data").rglob("*.tdms") if not str(p).endswith("_index.tdms"))
    splits = get_canonical_train_val_test_splits(all_files, split_mode="cross_specimen", seed=42, val_files_count=2)
    train_files = sorted(splits["train"])
    print(f"train scans: {len(train_files)}", flush=True)

    scans = {}  # (specimen, (sensor, waveform, liftoff)) -> dict(cscan padded, ref)
    offsets = get_spatial_topology_offsets("concentric_star", (2, 4, 7), 5)
    pad = int(max(2, np.abs(offsets).max()))
    for f in train_files:
        meta = extract_file_metadata(f)
        cond = (meta["sensor"], meta["waveform"], meta["liftoff"])
        cs = load_canonical_cscan_from_tdms(f)
        scans[(meta["specimen"], cond)] = {
            "padded": np.pad(cs, ((pad, pad), (pad, pad), (0, 0)), mode="edge"),
            "ref": corner_median_ref_patch(cs),
            "scan_id": len(scans),
        }
        print("loaded", meta["specimen"], cond, flush=True)

    specimens = sorted({k[0] for k in scans})
    conds_by_spec = {p: sorted({k[1] for k in scans if k[0] == p}) for p in specimens}
    common_conds = sorted(set.intersection(*[set(v) for v in conds_by_spec.values()]))
    print("specimens", specimens, "common conds", len(common_conds), flush=True)
    coords = [(r, c) for r in range(0, 270, 4) for c in range(0, 270, 4)]

    rng = np.random.RandomState(args.seed)
    BP, BQ = 32, 16
    pair_batches, quad_batches = [], []
    for _ in range(args.steps):
        pairs = []
        for _b in range(BP):
            p = specimens[rng.randint(len(specimens))]
            cs = conds_by_spec[p]
            c1, c2 = rng.choice(len(cs), size=2, replace=False)
            coord = coords[rng.randint(len(coords))]
            pairs.append((p, cs[c1], cs[c2], coord))
        quads = []
        for _b in range(BQ):
            p1, p2 = rng.choice(len(specimens), size=2, replace=False)
            c1, c2 = rng.choice(len(common_conds), size=2, replace=False)
            coord = coords[rng.randint(len(coords))]
            quads.append((specimens[p1], specimens[p2], common_conds[c1], common_conds[c2], coord))
        pair_batches.append(pairs)
        quad_batches.append(quads)

    def patch(spec_cond, coord):
        s = scans[spec_cond]
        r, c = coord[0] + pad, coord[1] + pad
        sr = r + offsets[:, 0]
        sc = c + offsets[:, 1]
        return s["padded"][sr, sc, :].reshape(5, 5, -1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = CrossConditionConfig(
        tokenizer_arch=args.tokenizer_arch,
        use_condition_token=False,
        pred_loss_type="normalized_l1",
        use_ema_target=True,
        seed=args.seed,
    )
    model = CrossConditionJEPA(cfg).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: 0.1 + 0.9 * max(0.0, 1.0 - t / max(args.steps, 1)))

    log = []
    for step in range(args.steps):
        xa = torch.stack([torch.from_numpy(patch((p, c1), co)).float() for p, c1, c2, co in pair_batches[step]]).to(device)
        xb = torch.stack([torch.from_numpy(patch((p, c2), co)).float() for p, c1, c2, co in pair_batches[step]]).to(device)
        ra = torch.stack([torch.from_numpy(scans[(p, c1)]["ref"]).float() for p, c1, c2, co in pair_batches[step]]).to(device)
        rb = torch.stack([torch.from_numpy(scans[(p, c2)]["ref"]).float() for p, c1, c2, co in pair_batches[step]]).to(device)
        Sa = torch.tensor([scans[(p, c1)]["scan_id"] for p, c1, c2, co in pair_batches[step]], device=device)
        Sb = torch.tensor([scans[(p, c2)]["scan_id"] for p, c1, c2, co in pair_batches[step]], device=device)
        out = model(xa, xb, rb, ra, scan_id=Sa, scan_id_b=Sb)
        loss = out["total_loss"]
        rect_val = 0.0
        if args.lam > 0:
            corners = []
            for (p1, p2, c1, c2, co) in quad_batches[step]:
                for spec_cond in [(p1, c1), (p2, c1), (p1, c2), (p2, c2)]:
                    corners.append(torch.from_numpy(patch(spec_cond, co)).float())
            xc = torch.stack(corners).to(device)  # [4*BQ,5,5,C] order (c,p): 00,01,10,11 per quad interleaved? built per quad sequential
            # corners list is per quad: [(p1,c1),(p2,c1),(p1,c2),(p2,c2)] -> reshape [BQ,4,...]
            xc = xc.reshape(BQ, 4, 5, 5, -1).reshape(BQ * 4, 5, 5, -1)
            toks, pos = model.tokenizer(xc)
            H = model.context_encoder(toks, pos)
            z = H.mean(dim=1).reshape(BQ, 4, -1)
            resid = z[:, 3] - z[:, 1] - z[:, 2] + z[:, 0]
            rect_loss = (resid ** 2).sum(dim=-1).mean()
            loss = loss + args.lam * rect_loss
            rect_val = float(rect_loss.detach().cpu())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        model.update_target_encoder(0.996)
        if step % 100 == 0 or step == args.steps - 1:
            rec = {"step": step, "total": float(loss.detach().cpu()), "pred": float(out["pred_loss"].detach().cpu()), "rect": rect_val}
            log.append(rec)
            print(rec, flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "log": log}, out_path)
    print("saved", out_path, "lam", args.lam)


if __name__ == "__main__":
    main()
