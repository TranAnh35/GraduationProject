"""CLI huấn luyện duy nhất của đường rebuild: `python -m src.train`.

Mặc định train trên toàn bộ source pool 16 file của `split_by_k`
(`--fold -1`); `--fold k` (0..7) giữ một ô condition (2 file) làm val theo
`leave_one_cell_out` (14 train / 2 val). File test không bao giờ vào dataset.
`--resume <checkpoint.pt>` tiếp tục train tới tổng `--epochs` (nạp weights +
optimizer + scaler + history + LR step).
Không còn khái niệm arm/control sau cắt tỉa 2026-12-17: hai cờ cơ chế còn
lại là `--no-ema` và `--no-vicreg` để chẩn đoán sụp đổ biểu diễn.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.data.pairs import build_pairs, pairs_to_file_tuples  # noqa: E402
from src.data.split import leave_one_cell_out, split_by_k  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402
from src.pipeline.trainer import RebuildTrainer  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="PECT rebuild JEPA training (single run path)")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fold", type=int, default=0,
                   help="0..7 = LOCO fold (train 14 / val 2, mặc định 0); "
                        "-1 = train cả 16 file pool")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--grid-stride", type=int, default=4)
    p.add_argument("--num-partitions", type=int, default=10,
                   help="số partition mẫu cặp mỗi epoch (macro-cycle, xem PairedPECTDataset)")
    p.add_argument("--samples-per-epoch", type=int, default=None,
                   help="giới hạn mẫu/epoch (smoke test); None = một partition")
    p.add_argument("--max-steps-per-epoch", type=int, default=None)
    p.add_argument("--no-ema", action="store_true", help="target = chính context encoder (stop-grad)")
    p.add_argument("--no-vicreg", action="store_true", help="tắt VICReg trên latent context")
    p.add_argument("--resume", default=None,
                   help="đường dẫn checkpoint.pt để tiếp tục train tới --epochs "
                        "(nạp weights + optimizer + scaler + history + LR step)")
    p.add_argument("--pair-families", default="S,C,M",
                   help="họ cặp được phép, cách nhau bởi dấu phẩy (mặc định tất cả)")
    p.add_argument("--num-workers", type=int, default=0,
                   help="DataLoader workers cho data loading (Colab nên 4)")
    p.add_argument("--pred-loss-type", default="l1",
                   choices=["l1", "normalized_l1"],
                   help="l1 = L1 thô trên latent (default, giữ gradient biên độ); "
                        "normalized_l1 = z-score từng probe (bất biến scale)")
    p.add_argument("--aux-decode-weight", type=float, default=0.0,
                   help="trọng số aux decode loss (latent -> 3 đại lượng vật lý "
                        "per-probe); 0 = tắt (canonical)")
    p.add_argument("--aux-channel-weights", default="1,1,1",
                   help="trọng số 3 kênh aux (amp,resid,peak) cách nhau bởi phẩy; "
                        "vd '0.2,1,0.2' nhấn kênh defect-sensitive resid_energy")
    p.add_argument("--tokenizer-type", default="linear",
                   choices=["linear", "mlp", "conv"],
                   help="projector 129->D: linear (canonical), mlp (nhieu lop), "
                        "conv (temporal conv stem)")
    p.add_argument("--num-target-rays", type=int, default=3,
                   choices=[2, 3, 4],
                   help="so tia lien tiep lam target trong wedge mask "
                        "(2=6tgt/19ctx, 3=9/16 canonical, 4=12/13)")
    p.add_argument("--star-radii", default="2,4,7",
                   help="3 ban kinh vong sao tinh bang px, cach nhau boi dau "
                        "phay (mac dinh '2,4,7' canonical; patch footprint = "
                        "2*max_r px)")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--data-dir", default="data")
    return p.parse_args(argv)


def build_config(args) -> CrossConditionConfig:
    return CrossConditionConfig(
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        grid_stride=args.grid_stride,
        num_partitions=args.num_partitions,
        samples_per_epoch=args.samples_per_epoch,
        use_ema_target=not args.no_ema,
        use_vicreg=not args.no_vicreg,
        pred_loss_type=args.pred_loss_type,
        aux_decode_weight=args.aux_decode_weight,
        aux_channel_weights=tuple(
            float(v) for v in args.aux_channel_weights.split(",")),
        tokenizer_type=args.tokenizer_type,
        num_target_rays=args.num_target_rays,
        star_radii=tuple(int(v) for v in args.star_radii.split(",")),
    )


def select_train_files(pool, fold: int):
    if fold < 0:
        return list(pool), []
    folds = leave_one_cell_out(pool)
    if fold >= len(folds):
        raise ValueError(f"--fold phải trong [-1, {len(folds) - 1}], nhận {fold}")
    return list(folds[fold]["train"]), list(folds[fold]["val"])


def main(argv=None) -> int:
    args = parse_args(argv)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    files = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.tdms"), recursive=True))
    files = [f for f in files if not f.endswith("_index.tdms")]
    split = split_by_k(files)
    train_files, val_files = select_train_files(split["source_pool"], args.fold)
    # Mọi họ cặp được phép (mặc định S/C/M) có cả hai file thuộc train của fold;
    # build_pairs vẫn kiểm tra đủ 224 cặp trên pool đầy đủ trước khi cắt.
    families = {f.strip() for f in args.pair_families.split(",") if f.strip()}
    pairs_all = build_pairs(split["source_pool"])
    allowed = pairs_to_file_tuples(
        [p for p in pairs_all if p["family"] in families
         and p["a"] in train_files and p["b"] in train_files])

    config = build_config(args)
    try:
        from rich.console import Console
        from rich.table import Table
        t = Table(title="PECT rebuild JEPA — run config", show_header=False)
        t.add_column("key", style="cyan", no_wrap=True)
        t.add_column("value")
        for k, v in [
            ("fold", f"{args.fold} (train={len(train_files)}, val={len(val_files)})"
             if args.fold >= 0 else f"-1 full pool ({len(train_files)} files)"),
            ("pairs", f"{len(allowed)} ({args.pair_families})"),
            ("epochs", args.epochs), ("batch", args.batch_size),
            ("lr", args.lr), ("grid_stride", args.grid_stride),
            ("partitions", args.num_partitions),
            ("samples/epoch", args.samples_per_epoch or "auto (total/partitions)"),
            ("ema", config.use_ema_target), ("vicreg", config.use_vicreg),
            ("pred_loss", config.pred_loss_type),
            ("aux_decode", config.aux_decode_weight),
            ("device", args.device), ("seed", args.seed),
            ("data_dir", args.data_dir),
            ("resume", args.resume or "-"),
        ]:
            t.add_row(k, str(v))
        Console().print(t)
    except ImportError:
        print(f"[train] ema={config.use_ema_target} vicreg={config.use_vicreg} "
              f"train_files={len(train_files)} val_files={len(val_files)} "
              f"pairs={len(allowed)}", flush=True)

    dataset = PairedPECTDataset(
        file_paths=train_files, grid_stride=args.grid_stride,
        samples_per_epoch=args.samples_per_epoch, num_partitions=args.num_partitions,
        star_radii=tuple(config.star_radii), seed=args.seed,
        allowed_file_pairs=allowed)
    model = CrossConditionJEPA(config)
    device = torch.device(args.device)
    trainer = RebuildTrainer(model, config, device=device)

    suffix = "ema" if config.use_ema_target else "stopgrad"
    if config.pred_loss_type != "l1":
        suffix += f"_{config.pred_loss_type}"
    if config.aux_decode_weight > 0:
        suffix += f"_aux{config.aux_decode_weight:g}"
    if not config.use_vicreg:
        suffix += "_novicreg"
    if args.fold >= 0:
        suffix += f"_fold{args.fold}"
    out_dir = args.out_dir or os.path.join("experiments", "rebuild", "runs", suffix)
    result = trainer.train(dataset, out_dir=out_dir, epochs=args.epochs,
                           max_steps_per_epoch=args.max_steps_per_epoch,
                           resume_ckpt=args.resume, num_workers=args.num_workers)
    manifest = {
        "run_path": "restart:src/train.py",
        "config": vars(config),
        "source_pool": split["source_pool"],
        "train_files": train_files,
        "val_files": val_files,
        "n_pairs": len(allowed),
        "pair_families": sorted(families),
        "trainer": result["manifest"],
        "git": _git_info(),
    }
    with open(os.path.join(out_dir, "run_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False, default=str)
    print(f"[train] xong -> {out_dir} final={result['manifest']['final']}", flush=True)
    return 0


def _git_info():
    try:
        return {
            "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip(),
            "branch": subprocess.check_output(["git", "rev-parse", "--abbrev-ref", "HEAD"], text=True).strip(),
            "dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()),
        }
    except Exception as exc:
        return {"error": str(exc)}


if __name__ == "__main__":
    raise SystemExit(main())
