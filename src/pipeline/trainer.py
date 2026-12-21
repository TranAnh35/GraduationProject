"""Trainer duy nhất của đường rebuild (thay `pretraining/trainer.py` cũ ở G1).

Phạm vi cố ý hẹp: một vòng lặp epoch trên `PairedPECTDataset`, EMA target theo
cờ config, checkpoint cuối + manifest JSON. Không downstream benchmark, không vẽ đồ
thị, không telemetry bằng GT — chấm điểm là việc của driver/estimator, tách
khỏi huấn luyện để không có đường nào đọc nhãn test trong lúc train.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import asdict
from typing import Any, Dict, Optional

import torch
from rich.console import Console
from rich.progress import (BarColumn, Progress, SpinnerColumn, TextColumn,
                           TimeRemainingColumn)
from rich.table import Table
from torch.utils.data import DataLoader

from ..models.cross_condition_jepa import CrossConditionJEPA

LOSS_KEYS = ("total_loss", "pred_loss", "var_loss", "cov_loss", "vicreg_loss",
             "aux_loss")
HISTORY_KEYS = ("epoch", *LOSS_KEYS, "lr", "seconds", "grad_norm", "ema_drift",
                "heldout_pred_loss")


def _get_console() -> Console:
    """Console auto; ép terminal khi PECT_RICH_TERMINAL=1 (subprocess trên Colab/Jupyter)."""
    if os.environ.get("PECT_RICH_TERMINAL"):
        return Console(force_terminal=True)
    return Console()


_console = _get_console()


def _scalar(value) -> float:
    if isinstance(value, torch.Tensor):
        return float(value.detach().float().cpu())
    return float(value)


class RebuildTrainer:
    def __init__(self, model: CrossConditionJEPA, config, device: Optional[torch.device] = None):
        self.model = model
        self.config = config
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    def _ema_drift(self) -> float:
        """||theta_target - theta_ctx||_2 trên toàn bộ tham số encoder."""
        total = 0.0
        for p_tgt, p_ctx in zip(self.model.target_encoder.parameters(),
                                self.model.context_encoder.parameters()):
            total += float(((p_tgt.detach() - p_ctx.detach()) ** 2).sum())
        return math.sqrt(total)

    def _ema_momentum(self, epoch: int) -> float:
        start = float(self.config.ema_momentum_start)
        end = float(self.config.ema_momentum_end)
        epochs = max(1, int(self.config.epochs))
        if epochs == 1:
            return end
        t = (epoch - 1) / (epochs - 1)
        return start + t * (end - start)

    def train(self, dataset, out_dir: str, epochs: Optional[int] = None,
              max_steps_per_epoch: Optional[int] = None, eval_fn=None,
              resume_ckpt: Optional[str] = None, num_workers: int = 0,
              pin_memory: Optional[bool] = None) -> Dict[str, Any]:
        cfg = self.config
        epochs = int(epochs or cfg.epochs)
        os.makedirs(out_dir, exist_ok=True)
        optimizer = torch.optim.AdamW(
            [p for p in self.model.parameters() if p.requires_grad],
            lr=float(cfg.lr), weight_decay=float(cfg.weight_decay), betas=(0.9, 0.999))
        total_steps = max(1, epochs * max(1, len(dataset) // max(1, int(cfg.batch_size))))
        warmup = max(1, int(getattr(cfg, "warmup_epochs", 1)) * max(1, len(dataset) // max(1, int(cfg.batch_size))))
        scaler = torch.amp.GradScaler(
            "cuda", enabled=bool(cfg.mixed_precision) and self.device.type == "cuda")

        def lr_at(step: int) -> float:
            if step < warmup:
                return float(cfg.lr) * (step + 1) / warmup
            t = (step - warmup) / max(1, total_steps - warmup)
            return float(cfg.min_lr) + 0.5 * (float(cfg.lr) - float(cfg.min_lr)) * (1 + math.cos(math.pi * min(1.0, t)))

        history: Dict[str, list] = {k: [] for k in HISTORY_KEYS}
        step = 0
        start_epoch = 1
        if resume_ckpt:
            ckpt = torch.load(resume_ckpt, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt["model_state"])
            saved_cfg = ckpt.get("config") or {}
            for key in ("seed", "batch_size", "lr", "grid_stride", "pred_loss_type",
                        "aux_decode_weight", "aux_channel_weights"):
                if key in saved_cfg and getattr(cfg, key, None) != saved_cfg[key]:
                    _console.print(
                        f"[yellow]resume: config.{key} hien tai={getattr(cfg, key)} "
                        f"khac checkpoint={saved_cfg[key]} - tiep tuc voi config moi[/]")
            if "optimizer_state" in ckpt:
                optimizer.load_state_dict(ckpt["optimizer_state"])
            if "scaler_state" in ckpt:
                scaler.load_state_dict(ckpt["scaler_state"])
            step = int(ckpt.get("step", 0))
            saved_hist = ckpt.get("history") or {}
            for k in HISTORY_KEYS:
                history[k] = list(saved_hist.get(k, []))
            start_epoch = int(ckpt.get("epoch", 0)) + 1
            _console.print(
                f"[bold green]resume[/] tu {resume_ckpt}: epoch={ckpt.get('epoch')} "
                f"step={step} -> train tiep toi epoch {epochs} "
                f"(con {max(0, epochs - ckpt.get('epoch', 0))} epoch)")

        checkpoint_path = os.path.join(out_dir, "checkpoint.pt")
        progress = Progress(
            SpinnerColumn(), TextColumn("[bold blue]{task.description}"),
            BarColumn(), TextColumn("{task.completed}/{task.total}"),
            TimeRemainingColumn(), console=_console)
        with progress:
            for epoch in range(start_epoch, epochs + 1):
                started = time.time()
                if hasattr(dataset, "set_epoch"):
                    dataset.set_epoch(epoch)
                loader = DataLoader(
                    dataset, batch_size=int(cfg.batch_size), shuffle=True,
                    num_workers=int(num_workers), drop_last=False,
                    pin_memory=self.device.type == "cuda" if pin_memory is None else pin_memory)
                self.model.train()
                sums: Dict[str, float] = {k: 0.0 for k in LOSS_KEYS}
                grad_sum = 0.0
                seen = 0
                task = progress.add_task(
                    f"epoch {epoch}/{epochs}", total=max(1, len(loader)))
                for batch in loader:
                    for group in optimizer.param_groups:
                        group["lr"] = lr_at(step)
                    x_a = batch["x_a"].to(self.device, non_blocking=True)
                    x_b = batch["x_b"].to(self.device, non_blocking=True)
                    scan_id = batch.get("scan_id")
                    scan_id = scan_id.to(self.device) if isinstance(scan_id, torch.Tensor) else None
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=scaler.is_enabled()):
                        out = self.model(x_a, x_b, scan_id=scan_id)
                        loss = out["total_loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"loss non-finite at epoch {epoch} step {step}: {loss}")
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    gn = torch.nn.utils.clip_grad_norm_(
                        [p for p in self.model.parameters() if p.requires_grad],
                        float(cfg.grad_clip_norm))
                    grad_sum += _scalar(gn)
                    scaler.step(optimizer)
                    scaler.update()
                    if getattr(cfg, "use_ema_target", True):
                        self.model.update_target_encoder(momentum=self._ema_momentum(epoch))
                    for k in LOSS_KEYS:
                        sums[k] += _scalar(out[k])
                    seen += 1
                    step += 1
                    progress.advance(task)
                    if max_steps_per_epoch is not None and seen >= int(max_steps_per_epoch):
                        break
                progress.remove_task(task)
                denom = max(1, seen)
                history["epoch"].append(epoch)
                for k in LOSS_KEYS:
                    history[k].append(sums[k] / denom)
                history["lr"].append(lr_at(step))
                history["seconds"].append(round(time.time() - started, 1))
                history["grad_norm"].append(grad_sum / denom)
                history["ema_drift"].append(self._ema_drift() if getattr(cfg, "use_ema_target", True) else 0.0)
                if eval_fn is not None:
                    self.model.eval()
                    try:
                        history["heldout_pred_loss"].append(float(eval_fn(self.model)))
                    finally:
                        self.model.train()
                else:
                    history["heldout_pred_loss"].append(None)
                _console.print(
                    f"[bold cyan]epoch {epoch}/{epochs}[/] "
                    + " ".join(f"{k}=[magenta]{history[k][-1]:.4f}[/]" for k in LOSS_KEYS)
                    + f" grad=[yellow]{history['grad_norm'][-1]:.3f}[/]"
                    f" ema_drift=[yellow]{history['ema_drift'][-1]:.4f}[/]"
                    + (f" heldout_pred=[green]{history['heldout_pred_loss'][-1]:.4f}[/]"
                       if history["heldout_pred_loss"][-1] is not None else "")
                    + f" [dim]({history['seconds'][-1]}s, lr={history['lr'][-1]:.2e})[/]")
                state = {
                    "model_state": self.model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "config": asdict(cfg),
                    "epoch": epoch,
                    "step": step,
                    "history": history,
                }
                torch.save(state, checkpoint_path)
                # Snapshot định kỳ để eval_latent so được các epoch giữa
                # (checkpoint.pt chỉ giữ bản mới nhất — thường là điểm overfit).
                if epoch % 5 == 0 or epoch == epochs:
                    torch.save(state, os.path.join(
                        out_dir, f"checkpoint_ep{epoch:03d}.pt"))

        table = Table(title=f"Training summary ({epochs} epochs)", show_lines=False)
        for col in ("epoch", "lr", *LOSS_KEYS, "grad_norm", "ema_drift", "heldout_pred_loss", "sec"):
            table.add_column(col)
        for i, ep in enumerate(history["epoch"]):
            row = [str(ep), f"{history['lr'][i]:.2e}"]
            row += [f"{history[k][i]:.4f}" for k in LOSS_KEYS]
            row += [f"{history['grad_norm'][i]:.3f}", f"{history['ema_drift'][i]:.4f}"]
            hp = history["heldout_pred_loss"][i]
            row += [f"{hp:.4f}" if hp is not None else "-", str(history["seconds"][i])]
            table.add_row(*row)
        _console.print(table)

        manifest = {
            "seed": cfg.seed,
            "epochs": epochs,
            "final": {k: history[k][-1] if history[k] else None for k in LOSS_KEYS},
            "checkpoint": "checkpoint.pt",
        }
        with open(os.path.join(out_dir, "trainer_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, ensure_ascii=False)
        return {"history": history, "manifest": manifest, "checkpoint": checkpoint_path}
