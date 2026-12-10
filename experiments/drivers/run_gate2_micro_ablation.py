"""
Gate 2 Controlled 4-Arm Micro-Ablation on 16-File Source-Only Pretraining.

Runs 4 controlled arms strictly sequentially on a single GPU under identical
hyperparameters (20 epochs, seed=42, cross_specimen source_only = 12 train + 4 val
= 16 files; completely excluding Rivet_v2, TMR, Chirp, z2 from JEPA pretraining):
  - opt0_baseline_16f   : current linear tokenizer + standard predictor
  - opt1_wiener_rtf_16f : physics-canonicalized Wiener RTF tokenizer (lam=1e-3)
  - opt2_ca_decond_16f  : zero-init multiplicative c_A encoder deconditioning
  - opt3_factorized_16f : canonical invariant predictor + c_B observation head

Evaluates Gate 2A (rank/shortcut/R2d), Gate 2B (Task 1 invariance/leakage), and
Gate 2C (Tasks 2-5 True Zero-Shot on 65 unseen test scans) using standard_suite.py.

Usage:
  python experiments/drivers/run_gate2_micro_ablation \
      --data_dir data --out_dir experiments/gate2_micro_ablation_16f --epochs 20
"""
from __future__ import annotations

import os as _os
import sys as _sys

# Standalone experiment driver: make the `src` package importable when run directly.
_DRIVER_SRC = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))), "src"
)
if _DRIVER_SRC not in _sys.path:
    _sys.path.insert(0, _DRIVER_SRC)

_DRIVER_DIR = _os.path.dirname(_os.path.abspath(__file__))
if _DRIVER_DIR not in _sys.path:
    _sys.path.insert(0, _DRIVER_DIR)

_DRIVER_REPO = _os.path.dirname(_os.path.dirname(_DRIVER_DIR))
if _DRIVER_REPO not in _sys.path:
    _sys.path.insert(0, _DRIVER_REPO)

import argparse
import gc
import json
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import numpy as np
import torch

from src.configs.config import CrossConditionConfig
from src.data.paired_dataset import PairedPECTDataset
from src.data.split import get_canonical_train_val_test_splits
from src.evaluate import load_ground_truth_masks
from src.pipeline.pretraining.trainer import CrossConditionTrainer
from src.utils.logger import CrossConditionLogger
from src.evaluation.cscan_extractor import CScanFeatureExtractor
from input_physics_pretest import _load_all_81_cscans, corner_bg_waveform
from src.evaluation.standard_suite import run_standard_5task_suite


def _set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _hist_at_epoch(history: Mapping[str, List[Any]], target_ep: int) -> Dict[str, Any]:
    eps = history.get("epoch", [])
    idx = None
    for i, e in enumerate(eps):
        if int(e) == int(target_ep):
            idx = i
            break
    if idx is None and eps:
        idx = len(eps) - 1
    if idx is None:
        return {}
    out: Dict[str, Any] = {}
    for k, vals in history.items():
        if isinstance(vals, list) and idx < len(vals):
            v = vals[idx]
            out[k] = float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
    return out


@torch.no_grad()
def _check_r2d_invariance(
    model: torch.nn.Module,
    extractor: CScanFeatureExtractor,
    sample_cscan: np.ndarray,
) -> Dict[str, float]:
    model.eval()
    trace = sample_cscan[0, 0, :].astype(np.float32)
    const_scan = np.broadcast_to(trace[None, None, :], (30, 30, trace.shape[0])).copy()
    feat_map = extractor.extract_full_cscan(const_scan)
    spatial_var = float(np.var(feat_map, axis=(0, 1)).max())

    t = np.linspace(0.0, 1.0, trace.shape[0], dtype=np.float32)
    swap_wave = (np.sin(2.0 * np.pi * 7.0 * t) - 0.3 * np.exp(-3.0 * t)).astype(np.float32)
    device = next(model.parameters()).device
    x_const = torch.from_numpy(trace).to(device).view(1, 1, 1, -1).expand(16, 5, 5, -1).clone()
    ref_swap = torch.from_numpy(swap_wave).to(device).view(1, 1, 1, -1).expand(16, 5, 5, -1).clone()
    feats_swap = model.extract_features(x_const, ref_patch=ref_swap)
    swap_var = float(feats_swap.var(dim=0, unbiased=False).max().item())
    return {"r2d_const_spatial_var": spatial_var, "r2d_ca_swap_var": swap_var}


def _check_projector_grads(
    model: torch.nn.Module,
    dataset: PairedPECTDataset,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, Optional[float]]:
    was_training = model.training
    model.train()
    model.zero_grad(set_to_none=True)

    items = [dataset[i] for i in range(min(16, len(dataset)))]
    x_a = torch.stack([it["x_a"] for it in items]).to(device)
    x_b = torch.stack([it["x_b"] for it in items]).to(device)
    ref_b = torch.stack([it["ref_b"] for it in items]).to(device)
    ref_a = torch.stack([it["ref_a"] for it in items]).to(device)
    scan_id = torch.tensor([it["scan_id"] for it in items], dtype=torch.long, device=device)
    scan_id_b = torch.tensor([it["scan_id_b"] for it in items], dtype=torch.long, device=device)

    with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
        out = model(x_a, x_b, ref_b, ref_a=ref_a, scan_id=scan_id, scan_id_b=scan_id_b, inv_scale=1.0)
        loss = out["total_loss"]
    loss.backward()

    def _norm(mod: Optional[torch.nn.Module]) -> Optional[float]:
        if mod is None:
            return None
        sq = 0.0
        has_grad = False
        for p in mod.parameters():
            if p.grad is not None:
                has_grad = True
                sq += float((p.grad.detach().float() ** 2).sum().item())
        return float(np.sqrt(sq)) if has_grad else None

    res = {
        "grad_spec_cond_proj_norm": _norm(getattr(model, "spec_cond_proj", None)),
        "grad_ca_decond_proj_norm": _norm(getattr(model, "ca_decond_proj", None)),
        "grad_obs_forward_head_norm": _norm(getattr(model, "obs_forward_head", None)),
        "sample_obs_loss": float(out["obs_loss"].detach().item()),
    }
    model.zero_grad(set_to_none=True)
    model.train(was_training)
    return res


def _evaluate_gates(arm_res: Mapping[str, Any]) -> Dict[str, Any]:
    ep5 = arm_res.get("epoch5", {})
    ep_end = arm_res.get("epoch_final", {})
    r2d = arm_res.get("r2d", {})
    suite = arm_res.get("suite_cross_specimen", {})

    t1 = suite.get("task1_representation_geometry", {})
    t1_align = t1.get("cross_condition_alignment", {}).get("by_axis", {}).get("overall", {})
    t1_leak = t1.get("domain_leakage_and_flaw_probe", {}).get("domain_leakage_loso_specimen", {})
    t2 = suite.get("task2_unsupervised_mahalanobis", {})
    t3 = suite.get("task3_object_detection", {})
    t5 = suite.get("task5_multitask_sizing", {}).get("known_location", {}).get("diameter_mm", {})

    r_eff5 = float(ep5.get("effective_rank", 0.0) or 0.0)
    sv5 = float(ep5.get("val_sound_var", 0.0) or 0.0)
    pl5 = float(ep5.get("pred_loss", 1.0) or 1.0)
    auc5 = float(ep5.get("val_auc", 0.0) or 0.0)
    r2d_var = float(r2d.get("r2d_const_spatial_var", 1.0))

    gate2a_kill = (
        r_eff5 < 20.0
        or sv5 < 0.05
        or r2d_var > 1e-4
        or (pl5 < 0.05 and auc5 < 0.60)
    )
    gate2a_pass = (
        not gate2a_kill
        and r_eff5 >= 30.0
        and sv5 >= 0.15
        and r2d_var < 1e-5
        and arm_res.get("grads", {}).get("grad_spec_cond_proj_norm") is not None
    )

    wf_leak = float(t1_leak.get("waveform_balanced_acc", 1.0))
    sn_leak = float(t1_leak.get("sensor_balanced_acc", 1.0))
    lf_leak = float(t1_leak.get("liftoff_balanced_acc", 1.0))
    flaw_cos = float(t1_align.get("centered_paired_cosine", 0.0))

    gate2b_kill = (wf_leak > 0.85) or (flaw_cos < 0.30)
    gate2b_pass = (not gate2b_kill) and (wf_leak < 0.55) and (flaw_cos >= 0.55)

    maha_ap = float(t2.get("object_ap", 0.0))
    lp_ap = float(t3.get("object_ap", 0.0))
    size_r2 = float(t5.get("r2", -99.0))
    size_rho = float(t5.get("spearman_r", 0.0))

    gate2c_kill = (maha_ap <= 0.0885) and (lp_ap <= 0.3201)
    gate2c_pass = (maha_ap > 0.12) and (lp_ap > 0.35) and (size_r2 > 0.15 or size_rho > 0.65)

    return {
        "gate2a": "PASS" if gate2a_pass else ("KILL" if gate2a_kill else "WARN"),
        "gate2b": "PASS" if gate2b_pass else ("KILL" if gate2b_kill else "WARN"),
        "gate2c": "PASS" if gate2c_pass else ("KILL" if gate2c_kill else "WARN"),
        "ep5_reff": r_eff5,
        "ep5_sound_var": sv5,
        "ep_final_reff": float(ep_end.get("effective_rank", 0.0) or 0.0),
        "ep_final_sound_var": float(ep_end.get("val_sound_var", 0.0) or 0.0),
        "sensor_leak": sn_leak,
        "waveform_leak": wf_leak,
        "liftoff_leak": lf_leak,
        "same_flaw_cos": flaw_cos,
        "maha_obj_ap": maha_ap,
        "lp_obj_ap": lp_ap,
        "size_d_r2": size_r2,
        "size_d_rho": size_rho,
    }


def _load_gate1_refs() -> Dict[str, Any]:
    g1_path = Path("experiments/pretest_input_physics_v2/pretest_summary.json")
    if not g1_path.exists():
        return {}
    try:
        data = json.loads(g1_path.read_text(encoding="utf-8"))
        reps = data.get("representations", {})
        out: Dict[str, Any] = {}
        for key in ("current_tokenizer_raw", "wiener_rtf_hybrid_lam0.001"):
            if key in reps:
                out[key] = reps[key]
        return out
    except Exception:
        return {}


def _write_gate2_report(summary: Mapping[str, Any], out_path: Path) -> None:
    lines = [
        "# Gate 2 — Controlled 4-Arm Micro-Ablation Report (16-File `cross_specimen` Source-Only)",
        "",
        f"- **Split**: `cross_specimen` (`train={summary['counts']['train']}`, `val={summary['counts']['val']}`, `test={summary['counts']['test']}`)",
        f"- **Pretrain Pool (`source_only`)**: {summary['counts']['pretrain']} base-domain files (`Corrosion` & `Rivet_v1`, `Hall_Air_Core` & `Hall_Pot_Core`, `Square` & `Gaussian`, `z1` & `z3`)",
        f"- **Excluded from Pretraining (100% True Zero-Shot Test)**: `Rivet_v2`, `TMR`, `Chirp`, `z2` ({summary['counts']['test']} scans)",
        f"- **Shared Budget**: {summary['epochs']} epochs, `seed=42`, `grid_stride={summary['grid_stride']}`, `samples_per_epoch={summary['samples_per_epoch']}`, `batch_size={summary['batch_size']}`",
        "",
        "## 1. Optimization Trajectory & Gate 2A (Rank, Sound Variance, Shortcut & R2d)",
        "",
        "| Arm | Ep5 Loss / Pred | Ep5 R_eff | Ep5 SndVar | Ep5 ValAUC | Final Loss / Pred / Inv | Final R_eff | Final SndVar | Final ValAUC | R2d ConstVar | R2d SwapVar | Grad `spec_cond` | Gate 2A |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for arm_name, arm in summary["arms"].items():
        e5 = arm["epoch5"]
        ef = arm["epoch_final"]
        r2d = arm["r2d"]
        g = arm["grads"]
        v = arm["verdict"]
        gspec = g.get("grad_spec_cond_proj_norm")
        gspec_s = f"{gspec:.4f}" if gspec is not None else "None"
        lines.append(
            f"| `{arm_name}` | {e5.get('total_loss', 0.0):.4f} / {e5.get('pred_loss', 0.0):.4f} | "
            f"{e5.get('effective_rank', 0.0):.1f}D | {e5.get('val_sound_var', 0.0):.4f} | {e5.get('val_auc', 0.0):.4f} | "
            f"{ef.get('total_loss', 0.0):.4f} / {ef.get('pred_loss', 0.0):.4f} / {ef.get('inv_loss', 0.0):.4f} | "
            f"{ef.get('effective_rank', 0.0):.1f}D | {ef.get('val_sound_var', 0.0):.4f} | {ef.get('val_auc', 0.0):.4f} | "
            f"{r2d['r2d_const_spatial_var']:.2e} | {r2d['r2d_ca_swap_var']:.2e} | {gspec_s} | **{v['gate2a']}** |"
        )

    lines.extend([
        "",
        "## 2. Gate 2B & 2C — True Zero-Shot 5-Task Benchmark (65 Unseen Test Scans)",
        "",
        "| Model / Baseline | Leak Sensor / Wave / Lift (LOSO) | Same-Flaw Cos (All / Sens / Wave / Lift) | Top-1 / Top-5 Retr | Unsup Maha PixAUC / ObjAP / FROC | LP PixAUC / ObjAP / FROC / POD | Rivet AUC (Maha / LP) | Size D MAE (mm) / R2 / rho | Gate 2B / 2C |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])

    def _suite_row(label: str, s: Mapping[str, Any], gate_str: str) -> str:
        t1 = s.get("task1_representation_geometry", {})
        t1_l = t1.get("domain_leakage_and_flaw_probe", {}).get("domain_leakage_loso_specimen", {})
        t1_axes = t1.get("cross_condition_alignment", {}).get("by_axis", {})
        t1_ov = t1_axes.get("overall", {})
        t2 = s.get("task2_unsupervised_mahalanobis", {})
        t3 = s.get("task3_object_detection", {})
        t4_m = s.get("task4_rivet_clutter_rejection", {}).get("mahalanobis", {})
        t4_l = s.get("task4_rivet_clutter_rejection", {}).get("linear_probe", {})
        t5 = s.get("task5_multitask_sizing", {}).get("known_location", {}).get("diameter_mm", {})
        return (
            f"| {label} | "
            f"{t1_l.get('sensor_balanced_acc', float('nan')):.3f} / "
            f"{t1_l.get('waveform_balanced_acc', float('nan')):.3f} / "
            f"{t1_l.get('liftoff_balanced_acc', float('nan')):.3f} | "
            f"{t1_ov.get('centered_paired_cosine', float('nan')):.4f} ("
            f"{t1_axes.get('cross_sensor', {}).get('centered_paired_cosine', float('nan')):.3f} / "
            f"{t1_axes.get('cross_waveform', {}).get('centered_paired_cosine', float('nan')):.3f} / "
            f"{t1_axes.get('cross_liftoff', {}).get('centered_paired_cosine', float('nan')):.3f}) | "
            f"{t1_ov.get('top1_retrieval', float('nan')):.4f} / {t1_ov.get('top5_retrieval', float('nan')):.4f} | "
            f"{t2.get('pixel_auroc_mean', float('nan')):.4f} / {t2.get('object_ap', float('nan')):.4f} / {t2.get('mean_froc', float('nan')):.4f} | "
            f"{t3.get('pixel_auroc_mean', float('nan')):.4f} / {t3.get('object_ap', float('nan')):.4f} / {t3.get('mean_froc', float('nan')):.4f} / {t3.get('operating_pod', float('nan')):.4f} | "
            f"{t4_m.get('rivet_auroc_mean', float('nan')):.4f} / {t4_l.get('rivet_auroc_mean', float('nan')):.4f} | "
            f"{t5.get('mae', float('nan')):.4f} / {t5.get('r2', float('nan')):+.4f} / {t5.get('spearman_r', float('nan')):+.4f} | "
            f"{gate_str} |"
        )

    for g1_name, g1_rep in _load_gate1_refs().items():
        s_g1 = dict(g1_rep.get("gate_1d_splits", {}).get("cross_specimen", {}))
        # Gate 1 pretest skipped alignment inside standard_suite and stored it under gate_1c_alignment
        if "task1_representation_geometry" in s_g1 and not s_g1["task1_representation_geometry"].get("cross_condition_alignment"):
            s_g1["task1_representation_geometry"] = dict(s_g1["task1_representation_geometry"])
            s_g1["task1_representation_geometry"]["cross_condition_alignment"] = g1_rep.get("gate_1c_alignment", {})
        lines.append(_suite_row(f"`[Gate1 No-JEPA] {g1_name}`", s_g1, "REF"))

    for arm_name, arm in summary["arms"].items():
        v = arm["verdict"]
        lines.append(_suite_row(f"`{arm_name}`", arm["suite_cross_specimen"], f"**{v['gate2b']} / {v['gate2c']}**"))

    lines.extend([
        "",
        "## 3. OOD Slice Breakdown (`LP PixAUC` by Sensor, Waveform, Specimen, Liftoff)",
        "",
        "| Arm | Sensor (`Hall_Air` / `Hall_Pot` / `TMR` LP PixAUC) | Waveform (`Square` / `Gaussian` / `Chirp` LP PixAUC) | Specimen (`Corrosion` / `Rivet_v1` / `Rivet_v2` LP PixAUC) | Liftoff (`z1` / `z2` / `z3` LP PixAUC) |",
        "|---|---|---|---|---|",
    ])
    for arm_name, arm in summary["arms"].items():
        ax = arm["suite_cross_specimen"]["task3_object_detection"]["by_axis"]
        bs = ax.get("sensor", {})
        bw = ax.get("waveform", {})
        bsp = ax.get("specimen", {})
        bl = ax.get("liftoff", {})

        def _px(d, k):
            return f"{d[k]['pixel_auroc']:.4f}" if k in d else "n/a"

        lines.append(
            f"| `{arm_name}` | "
            f"{_px(bs, 'Hall_Air_Core')} / {_px(bs, 'Hall_Pot_Core')} / {_px(bs, 'TMR')} | "
            f"{_px(bw, 'Square')} / {_px(bw, 'Gaussian')} / {_px(bw, 'Chirp')} | "
            f"{_px(bsp, 'Corrosion')} / {_px(bsp, 'Rivet_v1')} / {_px(bsp, 'Rivet_v2')} | "
            f"{_px(bl, 'z1')} / {_px(bl, 'z2')} / {_px(bl, 'z3')} |"
        )

    lines.extend([
        "",
        "## 4. Few-Shot Recovery & Sizing Detail (Depth / Volume)",
        "",
        "| Arm | Few-Shot 1-shot / 3-shot / 6-shot LP ObjAP | Depth MAE (mm) / R2 / rho | Volume MAE (mm3) / R2 / rho | Elapsed (s) |",
        "|---|---:|---:|---:|---:|",
    ])
    for arm_name, arm in summary["arms"].items():
        s = arm["suite_cross_specimen"]
        bs = s.get("task1_representation_geometry", {}).get("few_shot_label_efficiency", {}).get("by_shot", {})
        fs1 = bs.get("1", {}).get("object_ap_mean", float("nan"))
        fs3 = bs.get("3", {}).get("object_ap_mean", float("nan"))
        fs6 = bs.get("6", {}).get("object_ap_mean", float("nan"))
        dep = s["task5_multitask_sizing"]["known_location"]["depth_mm"]
        vol = s["task5_multitask_sizing"]["known_location"]["volume_mm3"]
        lines.append(
            f"| `{arm_name}` | {fs1:.4f} / {fs3:.4f} / {fs6:.4f} | "
            f"{dep['mae']:.4f} / {dep['r2']:+.4f} / {dep['spearman_r']:+.4f} | "
            f"{vol['mae']:.2f} / {vol['r2']:+.4f} / {vol['spearman_r']:+.4f} | {arm['elapsed_sec']:.1f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 2 4-Arm Micro-Ablation on 16-file source_only")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="experiments/gate2_micro_ablation_16f")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--samples_per_epoch", type=int, default=4096)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--grid_stride", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report_only", action="store_true", help="Re-evaluate gate verdicts and regenerate gate2_report.md from existing gate2_summary.json without GPU training")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        json_path = out_dir / "gate2_summary.json"
        md_path = out_dir / "gate2_report.md"
        summary = json.loads(json_path.read_text(encoding="utf-8"))
        for arm_name, arm in summary["arms"].items():
            arm["verdict"] = _evaluate_gates(arm)
            v = arm["verdict"]
            print(
                f"[{arm_name}] Gate2A={v['gate2a']} Gate2B={v['gate2b']} Gate2C={v['gate2c']} | "
                f"MahaObjAP={v['maha_obj_ap']:.4f} LPObjAP={v['lp_obj_ap']:.4f} "
                f"SizeR2={v['size_d_r2']:+.4f} SameFlawCos={v['same_flaw_cos']:.4f}",
                flush=True,
            )
        json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
        _write_gate2_report(summary, md_path)
        print(f"[Gate 2] Regenerated report -> {md_path}", flush=True)
        return

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Gate 2] Device={device}, loading 81 canonical TDMS scans...", flush=True)
    all_files, cscans, metas = _load_all_81_cscans(args.data_dir)
    raw_gts = load_ground_truth_masks(args.data_dir)
    gt_masks = {sp: v["mask"] for sp, v in raw_gts.items()}
    cad_configs = {sp: v["config"] for sp, v in raw_gts.items() if v.get("config") is not None}

    splits = get_canonical_train_val_test_splits(all_files, split_mode="cross_specimen", seed=args.seed)
    pretrain_files = sorted(set(list(splits["train"]) + list(splits["val"])))
    print(
        f"[Gate 2] Splits: train={len(splits['train'])}, val={len(splits['val'])}, "
        f"test={len(splits['test'])}, pretrain(source_only)={len(pretrain_files)}",
        flush=True,
    )

    val_scans = []
    for tdms_p in splits["val"]:
        spec = metas[tdms_p]["specimen"]
        if spec in gt_masks:
            val_scans.append({
                "cscan": cscans[tdms_p],
                "gt_mask": gt_masks[spec],
                "name": os.path.basename(tdms_p),
            })

    bg_waves = {fp: corner_bg_waveform(c) for fp, c in cscans.items()}
    bg_sigs = {
        fp: np.array([
            float(np.log1p(np.std(bg_waves[fp]))),
            float(np.log1p(np.ptp(bg_waves[fp]))),
        ], dtype=np.float32)
        for fp in cscans
    }

    # Build source-only 16-file PairedPECTDataset once and reuse deterministically across all 4 arms
    dataset = PairedPECTDataset(
        file_paths=pretrain_files,
        grid_stride=args.grid_stride,
        samples_per_epoch=args.samples_per_epoch,
        num_partitions=10,
        star_radii=(2, 4, 7),
        transform_csv="data/ground_truth/raw_tdms_rotate_crop.csv",
    )

    arm_specs = [
        ("opt0_baseline_16f", dict(tokenizer_arch="linear", decondition_encoder_with_ca=False, factorized_obs_target=False)),
        ("opt1_wiener_rtf_16f", dict(tokenizer_arch="wiener_rtf", wiener_rtf_lam=1e-3, decondition_encoder_with_ca=False, factorized_obs_target=False)),
        ("opt2_ca_decond_16f", dict(tokenizer_arch="linear", decondition_encoder_with_ca=True, factorized_obs_target=False)),
        ("opt3_factorized_16f", dict(tokenizer_arch="linear", decondition_encoder_with_ca=False, factorized_obs_target=True, obs_target_weight=0.25)),
    ]

    arm_results: Dict[str, Any] = {}
    sample_cscan = cscans[splits["val"][0]]

    for arm_name, overrides in arm_specs:
        t_arm = time.time()
        print(f"\n========== [Gate 2] Running Arm: {arm_name} ==========", flush=True)
        _set_seed(args.seed)

        run_dir = str(out_dir / arm_name)
        cfg_kwargs = dict(
            exp_name=arm_name,
            add_timestamp=False,
            epochs=args.epochs,
            warmup_epochs=5,
            early_stopping_patience=0,
            diverge_patience=0,
            eval_val_every=1,
            best_reff_floor_ratio=0.5,
            split_mode="cross_specimen",
            pretrain_scope="source_only",
            batch_size=args.batch_size,
            grid_stride=args.grid_stride,
            star_radii=(2, 4, 7),
            num_partitions=10,
            samples_per_epoch=args.samples_per_epoch,
            lr=1e-3,
            min_lr=1e-5,
            weight_decay=1e-4,
            embed_dim=64,
            continuous_pos_embed=True,
            contiguous_masking=True,
            scan_centered_inv=True,
            scan_centered_vicreg=True,
            use_condition_token=True,
            condition_modulation="cross_attention",
            inv_weight=0.5,
            inv_cosine=True,
            inv_predictor=True,
            inv_trim_q=0.75,
            inv_start_epoch=6,
            inv_ramp_epochs=5,
            pred_loss_type="normalized_l1",
            anti_hijack_ratio=0.0,
            data_dir=args.data_dir,
            transform_csv="data/ground_truth/raw_tdms_rotate_crop.csv",
            exp_dir=run_dir,
            checkpoint_dir=os.path.join(run_dir, "checkpoints"),
            eval_dir=os.path.join(run_dir, "evaluation_results"),
            visualizations_dir=os.path.join(run_dir, "visualizations"),
        )
        cfg_kwargs.update(overrides)
        cfg = CrossConditionConfig(**cfg_kwargs)

        logger = CrossConditionLogger(run_dir=run_dir, run_name=arm_name, config=cfg)
        trainer = CrossConditionTrainer(config=cfg, device=device, logger=logger, val_scans=val_scans)
        best_ckpt = trainer.train(dataset=dataset, epochs=args.epochs)

        # Evaluate strictly at epoch 20 (latest checkpoint) so all 4 arms match identical compute budget
        latest_ckpt = os.path.join(cfg.checkpoint_dir, "latest_cross_condition_jepa.pt")
        eval_ckpt = latest_ckpt if os.path.exists(latest_ckpt) else best_ckpt
        ckpt_data = torch.load(eval_ckpt, map_location=device, weights_only=False)
        trainer.model.load_state_dict(ckpt_data["model_state_dict"], strict=True)
        trainer.model.eval()

        grad_info = _check_projector_grads(trainer.model, dataset, device, cfg.mixed_precision)
        extractor = CScanFeatureExtractor(
            model=trainer.model,
            device=device,
            batch_size=8192,
            use_amp=cfg.mixed_precision,
        )
        r2d_info = _check_r2d_invariance(trainer.model, extractor, sample_cscan)

        print(f"[{arm_name}] Extracting full 270x270 features across 81 scans...", flush=True)
        fmaps = {fp: extractor.extract_full_cscan(c) for fp, c in cscans.items()}
        suite_res = run_standard_5task_suite(
            fmaps,
            metas,
            gt_masks,
            cad_configs,
            train_ids=splits["train"],
            val_ids=splits["val"],
            test_ids=splits["test"],
            bg_sigs_by_scan=bg_sigs,
            seed=args.seed,
            run_few_shot=True,
            skip_alignment=False,
            skip_domain_leakage=False,
        )

        ep5 = _hist_at_epoch(trainer.history, min(5, args.epochs))
        ep_final = _hist_at_epoch(trainer.history, args.epochs)
        arm_payload: Dict[str, Any] = {
            "overrides": overrides,
            "eval_checkpoint": eval_ckpt,
            "best_checkpoint": best_ckpt,
            "elapsed_sec": round(time.time() - t_arm, 2),
            "epoch5": ep5,
            "epoch_final": ep_final,
            "history": trainer.history,
            "grads": grad_info,
            "r2d": r2d_info,
            "suite_cross_specimen": suite_res,
        }
        arm_payload["verdict"] = _evaluate_gates(arm_payload)
        arm_results[arm_name] = arm_payload

        print(
            f"[{arm_name}] Done in {arm_payload['elapsed_sec']}s | "
            f"Gate2A={arm_payload['verdict']['gate2a']} "
            f"Gate2B={arm_payload['verdict']['gate2b']} "
            f"Gate2C={arm_payload['verdict']['gate2c']} | "
            f"MahaObjAP={arm_payload['verdict']['maha_obj_ap']:.4f} "
            f"LPObjAP={arm_payload['verdict']['lp_obj_ap']:.4f} "
            f"SizeR2={arm_payload['verdict']['size_d_r2']:+.4f}",
            flush=True,
        )

        del fmaps, extractor, trainer, ckpt_data
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    summary: Dict[str, Any] = {
        "split_mode": "cross_specimen",
        "pretrain_scope": "source_only",
        "epochs": args.epochs,
        "grid_stride": args.grid_stride,
        "samples_per_epoch": args.samples_per_epoch,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "counts": {
            "all": len(all_files),
            "pretrain": len(pretrain_files),
            "train": len(splits["train"]),
            "val": len(splits["val"]),
            "test": len(splits["test"]),
        },
        "arms": arm_results,
    }

    json_path = out_dir / "gate2_summary.json"
    md_path = out_dir / "gate2_report.md"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_gate2_report(summary, md_path)
    print(f"\n[Gate 2] All 4 arms completed in {summary['total_elapsed_sec']}s -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
