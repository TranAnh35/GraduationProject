"""
Gate 2B Controlled 2-Arm Refinement on 16-File Source-Only Pretraining.

Addresses the two bottlenecks identified in Gate 2:
  1. `wiener_rtf_hybrid` tokenizer: balanced 16D impulse + 16D explicit energy
     contrasts + 32D SNR-weighted spectral RTF (prevents 128D irfft drowning out
     local spatial energy cues, using P_y_max Tikhonov normalization).
  2. `center_diff_r3` readout ([h_center, h_center - mean(h_r3)]) + increased
     16-file step budget (30 epochs, grid_stride=2, samples_per_epoch=16384 =>
     3,840 optimizer steps) and softer inv_weight=0.20 (ramps epochs 8..16).

Runs two arms strictly sequentially on GPU:
  - opt1h_wiener_hybrid_16f : wiener_rtf_hybrid + center_diff_r3 + standard c_B predictor
  - opt1h_plus_opt3_16f     : wiener_rtf_hybrid + center_diff_r3 + factorized_obs_target=True

Evaluates center_diff_r3 (primary, full 5-Task suite) alongside h_center and
mean readouts in a single GPU extraction pass over all 81 scans.

Usage:
  python experiments/drivers/run_gate2b_wiener_hybrid \
      --data_dir data --out_dir experiments/gate2b_wiener_hybrid_16f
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
import time
from pathlib import Path
from typing import Any, Dict, Mapping

import numpy as np
import torch

from src.configs.config import CrossConditionConfig
from src.data.paired_dataset import PairedPECTDataset, corner_median_ref_patch
from src.data.split import get_canonical_train_val_test_splits
from src.data.topologies import ConcentricStarTopology
from src.evaluate import load_ground_truth_masks
from src.pipeline.pretraining.trainer import CrossConditionTrainer
from src.utils.logger import CrossConditionLogger
from src.evaluation.cscan_extractor import CScanFeatureExtractor
from input_physics_pretest import _load_all_81_cscans, corner_bg_waveform
from run_gate2_micro_ablation import (
    _check_projector_grads,
    _check_r2d_invariance,
    _evaluate_gates,
    _hist_at_epoch,
    _load_gate1_refs,
    _set_seed,
)
from src.evaluation.standard_suite import run_standard_5task_suite


@torch.no_grad()
def _extract_multi_readout_81_scans(
    model: torch.nn.Module,
    cscans: Mapping[str, np.ndarray],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 8192,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Extracts center_diff_r3, h_center, and mean across all 81 scans in one pass."""
    model.eval()
    topo = ConcentricStarTopology(star_radii=tuple(model.config.star_radii))
    offsets = topo.offsets
    pad = int(np.max(np.abs(offsets)))
    use_ref = str(getattr(model.config, "tokenizer_arch", "linear")).startswith("wiener_rtf") or bool(
        getattr(model.config, "decondition_encoder_with_ca", False)
    )

    readouts: Dict[str, Dict[str, np.ndarray]] = {
        "center_diff_r3": {},
        "h_center": {},
        "mean": {},
    }
    for fp, cscan in cscans.items():
        H, W, C = cscan.shape
        padded = np.pad(cscan, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        rr, cc = np.meshgrid(np.arange(H) + pad, np.arange(W) + pad, indexing="ij")
        r_idx = rr.reshape(-1, 1) + offsets[None, :, 0]
        c_idx = cc.reshape(-1, 1) + offsets[None, :, 1]
        patches = padded[r_idx, c_idx].reshape(-1, 5, 5, C)

        ref_single = (
            torch.from_numpy(corner_median_ref_patch(cscan)).to(device) if use_ref else None
        )
        chunks = {k: [] for k in readouts}
        for i in range(0, patches.shape[0], batch_size):
            xb = torch.from_numpy(patches[i:i + batch_size]).to(device, non_blocking=True)
            rb = ref_single.unsqueeze(0).expand(xb.shape[0], -1, -1, -1) if ref_single is not None else None
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                toks, pos = model.tokenizer(xb, ref_patch=rb)
                hall = model.context_encoder(toks, pos)
            hc = hall[:, 0, :].float()
            hm = hall[:, 1:, :].mean(dim=1).float()
            hr3 = hall[:, 17:, :].mean(dim=1).float()
            chunks["center_diff_r3"].append(torch.cat([hc, hc - hr3], dim=-1).cpu().numpy())
            chunks["h_center"].append(hc.cpu().numpy())
            chunks["mean"].append(torch.cat([hc, hm], dim=-1).cpu().numpy())

        for k in readouts:
            readouts[k][fp] = np.concatenate(chunks[k], axis=0).reshape(H, W, -1).astype(np.float32)

    return readouts


def _load_gate2_refs() -> Dict[str, Any]:
    g2_path = Path("experiments/gate2_micro_ablation_16f/gate2_summary.json")
    if not g2_path.exists():
        return {}
    try:
        data = json.loads(g2_path.read_text(encoding="utf-8"))
        arms = data.get("arms", {})
        return {k: arms[k] for k in ("opt0_baseline_16f", "opt1_wiener_rtf_16f") if k in arms}
    except Exception:
        return {}


def _write_gate2b_report(summary: Mapping[str, Any], out_path: Path) -> None:
    lines = [
        "# Gate 2B — Wiener RTF Hybrid + `center_diff_r3` Report (16-File `cross_specimen` Source-Only)",
        "",
        f"- **Split**: `cross_specimen` (`train={summary['counts']['train']}`, `val={summary['counts']['val']}`, `test={summary['counts']['test']}`)",
        f"- **Pretrain Pool (`source_only`)**: {summary['counts']['pretrain']} base-domain files (`Corrosion` & `Rivet_v1`, `Hall_Air_Core` & `Hall_Pot_Core`, `Square` & `Gaussian`, `z1` & `z3`)",
        f"- **Excluded from Pretraining (100% True Zero-Shot Test)**: `Rivet_v2`, `TMR`, `Chirp`, `z2` ({summary['counts']['test']} scans)",
        f"- **Budget**: {summary['epochs']} epochs, `seed={summary['seed']}`, `grid_stride={summary['grid_stride']}`, `samples_per_epoch={summary['samples_per_epoch']}`, `batch_size={summary['batch_size']}`, `inv_weight={summary['inv_weight']}` (ramp ep 8..16)",
        "",
        "## 1. Optimization Trajectory & Gate 2A",
        "",
        "| Model | Ep5 Loss / Pred | Ep5 R_eff | Ep5 SndVar | Ep5 ValAUC | Final Loss / Pred / Inv | Final R_eff | Final SndVar | Final ValAUC | R2d ConstVar | R2d SwapVar | Grad `spec_cond` | Gate 2A |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    def _traj_row(name: str, arm: Mapping[str, Any]) -> str:
        e5 = arm["epoch5"]
        ef = arm["epoch_final"]
        r2d = arm["r2d"]
        g = arm["grads"]
        v = arm["verdict"]
        gspec = g.get("grad_spec_cond_proj_norm")
        gspec_s = f"{gspec:.4f}" if gspec is not None else "None"
        return (
            f"| `{name}` | {e5.get('total_loss', 0.0):.4f} / {e5.get('pred_loss', 0.0):.4f} | "
            f"{e5.get('effective_rank', 0.0):.1f}D | {e5.get('val_sound_var', 0.0):.4f} | {e5.get('val_auc', 0.0):.4f} | "
            f"{ef.get('total_loss', 0.0):.4f} / {ef.get('pred_loss', 0.0):.4f} / {ef.get('inv_loss', 0.0):.4f} | "
            f"{ef.get('effective_rank', 0.0):.1f}D | {ef.get('val_sound_var', 0.0):.4f} | {ef.get('val_auc', 0.0):.4f} | "
            f"{r2d['r2d_const_spatial_var']:.2e} | {r2d['r2d_ca_swap_var']:.2e} | {gspec_s} | **{v['gate2a']}** |"
        )

    g2_refs = _load_gate2_refs()
    for rname, rarm in g2_refs.items():
        lines.append(_traj_row(f"[Gate2 20ep] {rname}", rarm))
    for arm_name, arm in summary["arms"].items():
        lines.append(_traj_row(arm_name, arm))

    lines.extend([
        "",
        "## 2. True Zero-Shot 5-Task Benchmark (65 Unseen Test Scans — Primary `center_diff_r3`)",
        "",
        "| Model / Baseline | Leak Sens / Wave / Lift | Same-Flaw Cos (All / Sens / Wave / Lift) | Top-1 / Top-5 Retr | Unsup Maha PixAUC / ObjAP / FROC | LP PixAUC / ObjAP / FROC / POD | Rivet AUC (Maha / LP) | Size D MAE / R2 / rho | Depth MAE / R2 / rho | Gate 2B / 2C |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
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
        t5d = s.get("task5_multitask_sizing", {}).get("known_location", {}).get("diameter_mm", {})
        t5p = s.get("task5_multitask_sizing", {}).get("known_location", {}).get("depth_mm", {})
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
            f"{t5d.get('mae', float('nan')):.4f} / {t5d.get('r2', float('nan')):+.4f} / {t5d.get('spearman_r', float('nan')):+.4f} | "
            f"{t5p.get('mae', float('nan')):.4f} / {t5p.get('r2', float('nan')):+.4f} / {t5p.get('spearman_r', float('nan')):+.4f} | "
            f"{gate_str} |"
        )

    for g1_name, g1_rep in _load_gate1_refs().items():
        s_g1 = dict(g1_rep.get("gate_1d_splits", {}).get("cross_specimen", {}))
        if "task1_representation_geometry" in s_g1 and not s_g1["task1_representation_geometry"].get("cross_condition_alignment"):
            s_g1["task1_representation_geometry"] = dict(s_g1["task1_representation_geometry"])
            s_g1["task1_representation_geometry"]["cross_condition_alignment"] = g1_rep.get("gate_1c_alignment", {})
        lines.append(_suite_row(f"`[Gate1 No-JEPA] {g1_name}`", s_g1, "REF"))

    for rname, rarm in g2_refs.items():
        v = rarm["verdict"]
        lines.append(_suite_row(f"`[Gate2 20ep] {rname}`", rarm["suite_cross_specimen"], f"**{v['gate2b']} / {v['gate2c']}**"))

    for arm_name, arm in summary["arms"].items():
        v = arm["verdict"]
        lines.append(_suite_row(f"`{arm_name}`", arm["suite_cross_specimen"], f"**{v['gate2b']} / {v['gate2c']}**"))

    lines.extend([
        "",
        "## 3. Readout Trade-Off Comparison (`center_diff_r3` vs `h_center` vs `mean`)",
        "",
        "| Arm | Readout | Maha PixAUC / ObjAP / FROC | LP PixAUC / ObjAP / FROC / POD | Rivet AUC (Maha / LP) | Size D MAE / R2 / rho | Depth MAE / R2 / rho |",
        "|---|---|---:|---:|---:|---:|---:|",
    ])
    for arm_name, arm in summary["arms"].items():
        ro_map = {
            "center_diff_r3": arm["suite_cross_specimen"],
            "h_center": arm["readout_ablations"]["h_center"],
            "mean": arm["readout_ablations"]["mean"],
        }
        for ro_name, s in ro_map.items():
            t2 = s["task2_unsupervised_mahalanobis"]
            t3 = s["task3_object_detection"]
            t4m = s["task4_rivet_clutter_rejection"]["mahalanobis"]
            t4l = s["task4_rivet_clutter_rejection"]["linear_probe"]
            t5d = s["task5_multitask_sizing"]["known_location"]["diameter_mm"]
            t5p = s["task5_multitask_sizing"]["known_location"]["depth_mm"]
            lines.append(
                f"| `{arm_name}` | `{ro_name}` | "
                f"{t2['pixel_auroc_mean']:.4f} / {t2['object_ap']:.4f} / {t2['mean_froc']:.4f} | "
                f"{t3['pixel_auroc_mean']:.4f} / {t3['object_ap']:.4f} / {t3['mean_froc']:.4f} / {t3['operating_pod']:.4f} | "
                f"{t4m['rivet_auroc_mean']:.4f} / {t4l['rivet_auroc_mean']:.4f} | "
                f"{t5d['mae']:.4f} / {t5d['r2']:+.4f} / {t5d['spearman_r']:+.4f} | "
                f"{t5p['mae']:.4f} / {t5p['r2']:+.4f} / {t5p['spearman_r']:+.4f} |"
            )

    lines.extend([
        "",
        "## 4. OOD Slice Breakdown (`LP PixAUC` on `center_diff_r3`)",
        "",
        "| Arm | Sensor (`Hall_Air` / `Hall_Pot` / `TMR`) | Waveform (`Square` / `Gaussian` / `Chirp`) | Specimen (`Corrosion` / `Rivet_v1` / `Rivet_v2`) | Liftoff (`z1` / `z2` / `z3`) | Few-Shot 1/3/6 ObjAP | Elapsed (s) |",
        "|---|---|---|---|---|---:|---:|",
    ])
    for arm_name, arm in summary["arms"].items():
        s = arm["suite_cross_specimen"]
        ax = s["task3_object_detection"]["by_axis"]
        bs, bw, bsp, bl = ax.get("sensor", {}), ax.get("waveform", {}), ax.get("specimen", {}), ax.get("liftoff", {})
        fs = s.get("task1_representation_geometry", {}).get("few_shot_label_efficiency", {}).get("by_shot", {})

        def _px(d, k):
            return f"{d[k]['pixel_auroc']:.4f}" if k in d else "n/a"

        lines.append(
            f"| `{arm_name}` | "
            f"{_px(bs, 'Hall_Air_Core')} / {_px(bs, 'Hall_Pot_Core')} / {_px(bs, 'TMR')} | "
            f"{_px(bw, 'Square')} / {_px(bw, 'Gaussian')} / {_px(bw, 'Chirp')} | "
            f"{_px(bsp, 'Corrosion')} / {_px(bsp, 'Rivet_v1')} / {_px(bsp, 'Rivet_v2')} | "
            f"{_px(bl, 'z1')} / {_px(bl, 'z2')} / {_px(bl, 'z3')} | "
            f"{fs.get('1', {}).get('object_ap_mean', float('nan')):.4f} / "
            f"{fs.get('3', {}).get('object_ap_mean', float('nan')):.4f} / "
            f"{fs.get('6', {}).get('object_ap_mean', float('nan')):.4f} | "
            f"{arm['elapsed_sec']:.1f} |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 2B 2-Arm Wiener Hybrid + center_diff_r3 Refinement")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="experiments/gate2b_wiener_hybrid_16f")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--samples_per_epoch", type=int, default=16384)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--grid_stride", type=int, default=2)
    parser.add_argument("--inv_weight", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report_only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        json_path = out_dir / "gate2b_summary.json"
        md_path = out_dir / "gate2b_report.md"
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
        _write_gate2b_report(summary, md_path)
        print(f"[Gate 2B] Regenerated report -> {md_path}", flush=True)
        return

    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Gate 2B] Device={device}, loading 81 canonical TDMS scans...", flush=True)
    all_files, cscans, metas = _load_all_81_cscans(args.data_dir)
    raw_gts = load_ground_truth_masks(args.data_dir)
    gt_masks = {sp: v["mask"] for sp, v in raw_gts.items()}
    cad_configs = {sp: v["config"] for sp, v in raw_gts.items() if v.get("config") is not None}

    splits = get_canonical_train_val_test_splits(all_files, split_mode="cross_specimen", seed=args.seed)
    pretrain_files = sorted(set(list(splits["train"]) + list(splits["val"])))
    print(
        f"[Gate 2B] Splits: train={len(splits['train'])}, val={len(splits['val'])}, "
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

    dataset = PairedPECTDataset(
        file_paths=pretrain_files,
        grid_stride=args.grid_stride,
        samples_per_epoch=args.samples_per_epoch,
        num_partitions=10,
        star_radii=(2, 4, 7),
        transform_csv="data/ground_truth/raw_tdms_rotate_crop.csv",
    )

    arm_specs = [
        (
            "opt1h_wiener_hybrid_16f",
            dict(
                tokenizer_arch="wiener_rtf_hybrid",
                wiener_rtf_lam=1e-3,
                spatial_pool_mode="center_diff_r3",
                factorized_obs_target=False,
            ),
        ),
        (
            "opt1h_plus_opt3_16f",
            dict(
                tokenizer_arch="wiener_rtf_hybrid",
                wiener_rtf_lam=1e-3,
                spatial_pool_mode="center_diff_r3",
                factorized_obs_target=True,
                obs_target_weight=0.25,
            ),
        ),
    ]

    arm_results: Dict[str, Any] = {}
    sample_cscan = cscans[splits["val"][0]]

    for arm_name, overrides in arm_specs:
        t_arm = time.time()
        print(f"\n========== [Gate 2B] Running Arm: {arm_name} ==========", flush=True)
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
            inv_weight=args.inv_weight,
            inv_cosine=True,
            inv_predictor=True,
            inv_trim_q=0.75,
            inv_start_epoch=8,
            inv_ramp_epochs=8,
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

        print(f"[{arm_name}] Single-pass multi-readout extraction across 81 scans...", flush=True)
        readouts = _extract_multi_readout_81_scans(
            trainer.model, cscans, device=device, use_amp=cfg.mixed_precision, batch_size=8192
        )

        suite_primary = run_standard_5task_suite(
            readouts["center_diff_r3"],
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

        readout_ablations: Dict[str, Any] = {}
        for ro_name in ("h_center", "mean"):
            readout_ablations[ro_name] = run_standard_5task_suite(
                readouts[ro_name],
                metas,
                gt_masks,
                cad_configs,
                train_ids=splits["train"],
                val_ids=splits["val"],
                test_ids=splits["test"],
                bg_sigs_by_scan=bg_sigs,
                seed=args.seed,
                run_few_shot=False,
                skip_alignment=True,
                skip_domain_leakage=True,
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
            "suite_cross_specimen": suite_primary,
            "readout_ablations": readout_ablations,
        }
        arm_payload["verdict"] = _evaluate_gates(arm_payload)
        arm_results[arm_name] = arm_payload

        v = arm_payload["verdict"]
        print(
            f"[{arm_name}] Done in {arm_payload['elapsed_sec']}s | "
            f"Gate2A={v['gate2a']} Gate2B={v['gate2b']} Gate2C={v['gate2c']} | "
            f"MahaObjAP={v['maha_obj_ap']:.4f} LPObjAP={v['lp_obj_ap']:.4f} "
            f"SizeR2={v['size_d_r2']:+.4f} SameFlawCos={v['same_flaw_cos']:.4f}",
            flush=True,
        )

        del readouts, extractor, trainer, ckpt_data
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
        "inv_weight": args.inv_weight,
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

    json_path = out_dir / "gate2b_summary.json"
    md_path = out_dir / "gate2b_report.md"
    json_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    _write_gate2b_report(summary, md_path)
    print(f"\n[Gate 2B] Both arms completed in {summary['total_elapsed_sec']}s -> {md_path}", flush=True)


if __name__ == "__main__":
    main()
