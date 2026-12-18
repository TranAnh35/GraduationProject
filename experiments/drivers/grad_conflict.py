"""grad_conflict.py — đo xung đột gradient giữa aux decode loss và main losses.

Câu hỏi: aux_decode_weight làm pred_loss xấu đi là do (a) gradient aux kéo
encoder ngược hướng pred/VICReg (xung đột tối ưu — có thể xử lý bằng
weighting/scheduling), hay (b) mâu thuẫn thông tin bản chất (capacity giới
hạn — chỉ chọn operating point)?

Cách đo: với checkpoint có aux_head (aux_decode_weight > 0), chạy vài batch
train-mode trên fold train, tại mỗi batch tính riêng
  g_main = ∂(pred_loss + vicreg_loss)/∂θ_encoder
  g_aux  = ∂aux_loss/∂θ_encoder
rồi cosine similarity per-param, weighted theo ||g_main||². Cosine âm mạnh
-> (a); gần 0 -> (b). Báo cáo mean cosine, % param âm, tỉ lệ norm gradient.

Chỉ áp dụng cho checkpoint có aux head; --no-aux-grad để đo VICReg vs pred
(không liên quan aux) nếu cần tham chiếu.
"""

import argparse
import glob
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.data.pairs import build_pairs, pairs_to_file_tuples  # noqa: E402
from src.data.split import leave_one_cell_out, split_by_k  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Aux-vs-main gradient conflict")
    p.add_argument("--ckpt", required=True, help="checkpoint có aux_head")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--steps", type=int, default=8, help="số batch đo")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--samples-per-epoch", type=int, default=8192)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", default="data")
    p.add_argument("--pair-families", default="S,C,M",
                   help="họ cặp train — phải khớp checkpoint đang chấm")
    return p.parse_args(argv)


def encoder_params(model):
    """Params nhận gradient từ cả aux lẫn main: context_encoder + tokenizer."""
    params = []
    for mod in (model.tokenizer, model.context_encoder):
        params += [p for p in mod.parameters() if p.requires_grad]
    return params


def main(argv=None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    pool = split_by_k(files)["source_pool"]
    fold = leave_one_cell_out(pool)[args.fold]
    train_files = list(fold["train"])

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = CrossConditionConfig(**{
        k: v for k, v in ckpt["config"].items()
        if k in CrossConditionConfig.__dataclass_fields__})
    if cfg.aux_decode_weight <= 0:
        raise SystemExit("checkpoint không có aux head (aux_decode_weight=0)")

    families = {f.strip() for f in args.pair_families.split(",") if f.strip()}
    pairs_all = build_pairs(pool)
    allowed = pairs_to_file_tuples(
        [p for p in pairs_all if p["family"] in families
         and p["a"] in train_files and p["b"] in train_files])
    ds = PairedPECTDataset(
        file_paths=train_files, grid_stride=cfg.grid_stride,
        samples_per_epoch=args.samples_per_epoch, num_partitions=1,
        star_radii=tuple(cfg.star_radii), seed=args.seed,
        allowed_file_pairs=allowed)

    model = CrossConditionJEPA(cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.train()

    params = encoder_params(model)
    print(f"[grad] fold={args.fold} pairs={len(allowed)} "
          f"encoder_params={len(params)} steps={args.steps} device={device}",
          flush=True)

    rows = []
    for step in range(args.steps):
        idx = int(np.random.RandomState(args.seed + step).randint(len(ds)))
        # một batch: lấy `batch-size` mẫu liên tiếp (partition đã xáo sẵn)
        items = [ds[(idx + j) % len(ds)] for j in range(args.batch_size)]
        xa = torch.stack([it["x_a"] for it in items]).to(device)
        xb = torch.stack([it["x_b"] for it in items]).to(device)
        sid = torch.stack([it["scan_id"] for it in items]).to(device)

        out = model(xa, xb, scan_id=sid)
        main_loss = out["pred_loss"] + out["vicreg_loss"]
        aux_loss = out["aux_loss"]

        g_main = torch.autograd.grad(main_loss, params, retain_graph=True)
        g_aux = torch.autograd.grad(aux_loss, params, retain_graph=True)

        num = den_m = den_a = 0.0
        wcos_sum = wnorm_sum = 0.0
        neg = zero = pos = 0
        for gm, ga in zip(g_main, g_aux):
            gm_f, ga_f = gm.float(), ga.float()
            nm = float(gm_f.norm())
            na = float(ga_f.norm())
            if nm < 1e-12 or na < 1e-12:
                zero += 1
                continue
            cos = float((gm_f * ga_f).sum() / (nm * na))
            w = nm * nm
            wcos_sum += cos * w
            wnorm_sum += w
            neg += cos < -0.05
            pos += cos > 0.05
        denom = wnorm_sum if wnorm_sum > 0 else 1.0
        rows.append({
            "step": step,
            "pred_loss": round(float(out["pred_loss"].detach().cpu()), 4),
            "vicreg_loss": round(float(out["vicreg_loss"].detach().cpu()), 4),
            "aux_loss": round(float(aux_loss.detach().cpu()), 4),
            "cos_weighted": round(wcos_sum / denom, 4),
            "neg_frac": round(neg / max(neg + pos, 1), 4),
            "zero_grad_params": zero,
        })
        print(f"[grad] step={step} pred={rows[-1]['pred_loss']} "
              f"vic={rows[-1]['vicreg_loss']} aux={rows[-1]['aux_loss']} "
              f"cos={rows[-1]['cos_weighted']} neg={rows[-1]['neg_frac']}",
              flush=True)

    cos_vals = [r["cos_weighted"] for r in rows]
    print(f"\n[grad] mean cos={np.mean(cos_vals):.4f} "
          f"std={np.std(cos_vals):.4f} -> "
          + ("XUNG DOT TOI UU (a)" if np.mean(cos_vals) < -0.1
             else "GAN TRUC (b - mau thuan thong tin)" if abs(np.mean(cos_vals)) < 0.1
             else "TUONG QUAN NHE"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
