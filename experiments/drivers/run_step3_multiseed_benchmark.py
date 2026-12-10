"""
Step 3 Multi-Seed IEEE Paper Benchmark Runner (Dual Protocol: cross_specimen & cross_condition).

Runs controlled causal arms across multiple random seeds (default: 42, 43, 44) on:
  - Protocol A (`cross_specimen`): 16 Base files (12 Train / 4 Val; excludes Rivet_v2, TMR, Chirp, z2) -> 65 Test
  - Protocol B (`cross_condition`): 24 Base files (18 Train / 6 Val; includes Rivet_v2 base) -> 57 Test

Arms:
  - ctrl0_random_init          : 0-epoch random-init wiener_rtf_hybrid + center_diff_r3
  - ctrl1_same_scan            : 30-epoch A -> A same-scan masked JEPA (no c_B, inv=0)
  - arm2_opt1h_cross_cond      : 30-epoch A -> B cross-condition + c_B predictor + L_inv
  - arm3_opt1h_opt3_factorized : 30-epoch A -> B + factorized observation head (obs_target_weight=0.25)

Features:
  - FM38 pair-stratified subsampling verified at epoch 1 for every trained arm/seed
  - Clean Step 2 evaluation: border_margin_px=7, detrend_l2 alongside maha, Otsu operating POD
  - Resumable via --skip_existing
  - Incremental auto-sync to Google Drive (or any mirror dir) via --sync_dir after every arm/seed
  - Offline aggregation via --report_only

Usage:
  python experiments/drivers/run_step3_multiseed_benchmark \
      --data_dir data \
      --out_dir experiments/cross_condition/runs/step3_multiseed_benchmark \
      --protocols cross_specimen cross_condition \
      --arms ctrl0_random_init ctrl1_same_scan arm2_opt1h_cross_cond arm3_opt1h_opt3_factorized \
      --seeds 42 43 44 --skip_existing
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
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from src.configs.config import CrossConditionConfig
from src.data.paired_dataset import PairedPECTDataset
from src.data.split import get_canonical_train_val_test_splits
from src.evaluate import load_ground_truth_masks
from src.models.cross_condition_jepa import CrossConditionJEPA
from src.pipeline.pretraining.trainer import CrossConditionTrainer
from src.utils.logger import CrossConditionLogger
from input_physics_pretest import _load_all_81_cscans
from run_gate2_micro_ablation import _hist_at_epoch, _set_seed
from run_gate2b_wiener_hybrid import _extract_multi_readout_81_scans
from src.evaluation.standard_suite import run_standard_5task_suite


ALL_PROTOCOLS: Tuple[str, ...] = ("cross_specimen", "cross_condition")
ALL_ARMS: Tuple[str, ...] = (
    "ctrl0_random_init",
    "ctrl1_same_scan",
    "arm2_opt1h_cross_cond",
    "arm3_opt1h_opt3_factorized",
)


def _build_arm_config(
    arm_name: str,
    protocol: str,
    data_dir: str,
    run_dir: Path,
    epochs: int,
    grid_stride: int,
    samples_per_epoch: int,
    batch_size: int,
    device: str,
    seed: int,
) -> CrossConditionConfig:
    if arm_name not in ALL_ARMS:
        raise ValueError(f"Unknown arm '{arm_name}'; expected one of {ALL_ARMS}.")

    is_ctrl0 = arm_name == "ctrl0_random_init"
    is_ctrl1 = arm_name == "ctrl1_same_scan"
    is_arm3 = arm_name == "arm3_opt1h_opt3_factorized"

    cfg = CrossConditionConfig(
        exp_name=f"{protocol}_{arm_name}_seed{seed}",
        add_timestamp=False,
        data_dir=str(data_dir),
        out_dir=str(run_dir.parent),
        split_mode=protocol,
        use_full_dataset=False,
        device=device,
        seed=seed,
        epochs=0 if is_ctrl0 else int(epochs),
        batch_size=int(batch_size),
        samples_per_epoch=int(samples_per_epoch),
        grid_stride=int(grid_stride),
        num_workers=0,
        eval_val_every=5,
        star_radii=(2, 4, 7),
        tokenizer_type="energy_adaptive",
        tokenizer_arch="wiener_rtf_hybrid",
        wiener_lambda=0.05,
        unified_latent=True,
        latent_disentanglement=False,
        two_stream_backbone=False,
        embed_dim=64,
        continuous_pos_embed=True,
        contiguous_masking=True,
        relative_energy_anchor=True,
        bi_directional_relative_energy=True,
        patch_polarity_align=True,
        spectral_condition_token=True,
        spectral_phase_encoding="cos_sin",
        use_condition_token=not is_ctrl1,
        condition_modulation="adaln",
        pred_loss_type="normalized_l1",
        ref_patch_mode="corner_median",
        var_weight=0.5,
        cov_weight=0.2,
        var_gamma=1.0,
        scan_centered_vicreg=True,
        inv_weight=0.0 if is_ctrl1 else 0.20,
        inv_start_epoch=8,
        inv_ramp_epochs=16,
        inv_cosine=True,
        scan_centered_inv=True,
        anti_hijack_ratio=0.0,
        self_focus_gamma=0.0,
        diverge_patience=0,
        lr=1e-3,
        min_lr=1e-5,
        warmup_epochs=3,
        weight_decay=1e-4,
        use_amp=(device == "cuda"),
        factorized_obs_target=is_arm3,
        obs_target_weight=0.25 if is_arm3 else 0.0,
    )
    return cfg


def _sync_to_mirror(out_dir: Path, sync_dir: Optional[Path], rel_subdirs: Sequence[Path] = ()) -> None:
    if sync_dir is None:
        return
    sync_dir.mkdir(parents=True, exist_ok=True)
    for rel in rel_subdirs:
        src = out_dir / rel
        if src.exists():
            dst = sync_dir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src, dst, dirs_exist_ok=True)
    for fname in ("step3_summary.json", "step3_report.md"):
        src_f = out_dir / fname
        if src_f.exists():
            shutil.copy2(src_f, sync_dir / fname)


def _train_and_eval_arm_seed(
    protocol: str,
    arm_name: str,
    seed: int,
    cscans: Mapping[str, np.ndarray],
    metas: Mapping[str, Mapping[str, str]],
    gt_masks: Mapping[str, np.ndarray],
    cad_configs: Mapping[str, Mapping[str, Any]],
    splits: Mapping[str, List[str]],
    data_dir: str,
    out_dir: Path,
    epochs: int,
    grid_stride: int,
    samples_per_epoch: int,
    batch_size: int,
    border_margin_px: int,
    device_str: str,
    skip_existing: bool,
) -> Dict[str, Any]:
    run_dir = out_dir / protocol / f"{arm_name}_seed{seed}"
    eval_json = run_dir / "arm_eval.json"
    if skip_existing and eval_json.exists():
        print(f"[SKIP] {protocol} | {arm_name} | seed={seed} -> {eval_json}")
        return json.loads(eval_json.read_text("utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    _set_seed(seed)
    device = torch.device(device_str if (device_str == "cuda" and torch.cuda.is_available()) else "cpu")

    cfg = _build_arm_config(
        arm_name=arm_name,
        protocol=protocol,
        data_dir=data_dir,
        run_dir=run_dir,
        epochs=epochs,
        grid_stride=grid_stride,
        samples_per_epoch=samples_per_epoch,
        batch_size=batch_size,
        device=str(device),
        seed=seed,
    )
    (run_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")

    pretrain_files = sorted(list(splits["train"]) + list(splits["val"]))
    train_ids = list(splits["train"])
    val_ids = list(splits["val"])
    test_ids = list(splits["test"])

    model = CrossConditionJEPA(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    pair_mode = "self_only" if arm_name == "ctrl1_same_scan" else "cross_only"

    train_meta: Dict[str, Any] = {
        "epochs_trained": 0,
        "pair_mode": pair_mode,
        "total_pairs": 0,
        "ep1_unique_pairs_seen": 0,
        "train_seconds": 0.0,
    }

    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = ckpt_dir / "best_cross_condition_jepa.pt"

    if arm_name != "ctrl0_random_init" and epochs > 0:
        ds = PairedPECTDataset(
            file_list=pretrain_files,
            config=cfg,
            preloaded_cscans={fp: cscans[fp] for fp in pretrain_files},
            pair_mode=pair_mode,
        )
        ds.set_epoch(1)
        ep1_pairs = (
            len(set(int(i // ds.coords_per_pair) for i in ds.active_indices))
            if ds.active_indices is not None
            else len(ds.pairs)
        )
        train_meta["total_pairs"] = len(ds.pairs)
        train_meta["ep1_unique_pairs_seen"] = int(ep1_pairs)
        print(
            f"[TRAIN] {protocol} | {arm_name} | seed={seed} | pairs={ep1_pairs}/{len(ds.pairs)} | "
            f"epochs={epochs} | samples/ep={samples_per_epoch} | stride={grid_stride}"
        )

        logger = CrossConditionLogger(out_dir=str(run_dir), config=cfg)
        trainer = CrossConditionTrainer(
            model=model,
            train_dataset=ds,
            config=cfg,
            logger=logger,
            val_files=val_ids,
        )
        t_tr = time.perf_counter()
        history = trainer.fit()
        train_meta["train_seconds"] = round(time.perf_counter() - t_tr, 2)
        train_meta["epochs_trained"] = int(epochs)
        train_meta["ep_final"] = _hist_at_epoch(history, epochs)
        if best_ckpt.exists():
            state = torch.load(best_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(state["model_state_dict"], strict=True)
        else:
            torch.save({"model_state_dict": model.state_dict(), "config": cfg.to_dict()}, best_ckpt)
    else:
        print(f"[CTRL0] {protocol} | {arm_name} | seed={seed} | 0-epoch random-init")
        torch.save({"model_state_dict": model.state_dict(), "config": cfg.to_dict()}, best_ckpt)

    t_ex = time.perf_counter()
    readouts = _extract_multi_readout_81_scans(
        model=model,
        cscans=cscans,
        device=device,
        use_amp=(device.type == "cuda"),
        batch_size=4096,
    )
    extract_sec = round(time.perf_counter() - t_ex, 2)

    t_ev = time.perf_counter()
    suite_primary = run_standard_5task_suite(
        feature_maps_by_scan=readouts["center_diff_r3"],
        meta_by_scan=metas,
        gt_masks=gt_masks,
        cad_configs=cad_configs,
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        seed=seed,
        run_few_shot=True,
        border_margin_px=border_margin_px,
        hc_maps_by_scan=readouts["h_center"],
        include_detrend_l2=True,
    )
    suite_mean = run_standard_5task_suite(
        feature_maps_by_scan=readouts["mean"],
        meta_by_scan=metas,
        gt_masks=gt_masks,
        cad_configs=cad_configs,
        train_ids=train_ids,
        val_ids=val_ids,
        test_ids=test_ids,
        seed=seed,
        run_few_shot=False,
        border_margin_px=border_margin_px,
        include_detrend_l2=False,
    )
    eval_sec = round(time.perf_counter() - t_ev, 2)

    result: Dict[str, Any] = {
        "protocol": protocol,
        "arm": arm_name,
        "seed": int(seed),
        "split_seed": 42,
        "n_params": int(n_params),
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "n_test": len(test_ids),
        "border_margin_px": int(border_margin_px),
        "train_meta": train_meta,
        "timing_sec": {
            "train": train_meta["train_seconds"],
            "extract_81_scans": extract_sec,
            "eval_suite": eval_sec,
            "total": round(time.perf_counter() - t0, 2),
        },
        "suite_center_diff_r3": suite_primary,
        "suite_mean": suite_mean,
    }
    eval_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    del model, readouts
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def _extract_flat_metrics(res: Mapping[str, Any]) -> Dict[str, Optional[float]]:
    s = res.get("suite_center_diff_r3", {})
    t1_align = s.get("task1_representation_geometry", {}).get("cross_condition_alignment", {}).get("by_axis", {}).get("overall", {})
    t1_leak = s.get("task1_representation_geometry", {}).get("domain_leakage_and_flaw_probe", {}).get("domain_leakage_loso_specimen", {})
    t2_det = s.get("task2_unsupervised_detrend_l2", {})
    t2_det_ax = t2_det.get("by_axis", {})
    t3 = s.get("task3_object_detection", {})
    t3_ax = t3.get("by_axis", {})
    t4 = s.get("task4_rivet_clutter_rejection", {})
    t5 = s.get("task5_multitask_sizing", {}).get("known_location", {})

    return {
        "det_pix_auc": t2_det.get("pixel_auroc_mean"),
        "det_obj_ap": t2_det.get("object_ap"),
        "det_froc": t2_det.get("mean_froc"),
        "det_rivet_auc": t4.get("detrend_l2", {}).get("rivet_auroc_mean"),
        "lp_pix_auc": t3.get("pixel_auroc_mean"),
        "lp_obj_ap": t3.get("object_ap"),
        "lp_froc": t3.get("mean_froc"),
        "lp_val_pod": t3.get("operating_pod"),
        "lp_otsu_pod": t3.get("operating_pod_otsu"),
        "lp_otsu_fp": t3.get("operating_fp_per_scan_otsu"),
        "lp_rivet_auc": t4.get("linear_probe", {}).get("rivet_auroc_mean"),
        "size_d_mae": t5.get("diameter_mm", {}).get("mae"),
        "size_d_r2": t5.get("diameter_mm", {}).get("r2"),
        "size_d_rho": t5.get("diameter_mm", {}).get("spearman_r"),
        "depth_r2": t5.get("depth_mm", {}).get("r2"),
        "depth_rho": t5.get("depth_mm", {}).get("spearman_r"),
        "same_flaw_cos": t1_align.get("centered_paired_cosine"),
        "top1": t1_align.get("top1_retrieval"),
        "top5": t1_align.get("top5_retrieval"),
        "leak_sensor": t1_leak.get("sensor_balanced_acc"),
        "leak_waveform": t1_leak.get("waveform_balanced_acc"),
        "leak_liftoff": t1_leak.get("liftoff_balanced_acc"),
        "det_tmr_auc": t2_det_ax.get("sensor", {}).get("TMR", {}).get("pixel_auroc"),
        "det_chirp_auc": t2_det_ax.get("waveform", {}).get("Chirp", {}).get("pixel_auroc"),
        "det_z2_auc": t2_det_ax.get("liftoff", {}).get("z2", {}).get("pixel_auroc"),
        "det_corr_auc": t2_det_ax.get("specimen", {}).get("Corrosion", {}).get("pixel_auroc"),
        "det_rivet_v2_auc": t2_det_ax.get("specimen", {}).get("Rivet_v2", {}).get("pixel_auroc"),
        "lp_tmr_auc": t3_ax.get("sensor", {}).get("TMR", {}).get("pixel_auroc"),
        "lp_chirp_auc": t3_ax.get("waveform", {}).get("Chirp", {}).get("pixel_auroc"),
        "lp_z2_auc": t3_ax.get("liftoff", {}).get("z2", {}).get("pixel_auroc"),
        "lp_corr_auc": t3_ax.get("specimen", {}).get("Corrosion", {}).get("pixel_auroc"),
        "lp_rivet_v2_auc": t3_ax.get("specimen", {}).get("Rivet_v2", {}).get("pixel_auroc"),
    }


def _fmt_ms(vals: Sequence[Optional[float]], signed: bool = False) -> str:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return "NA"
    mu = float(np.mean(clean))
    sd = float(np.std(clean)) if len(clean) > 1 else 0.0
    sign = "+" if signed else ""
    return f"{mu:{sign}.4f} ± {sd:.4f}" if len(clean) > 1 else f"{mu:{sign}.4f}"


def _load_all_existing_results(out_dir: Path) -> Dict[str, Dict[str, Dict[int, Dict[str, Any]]]]:
    collected: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    if not out_dir.exists():
        return collected
    for eval_path in sorted(out_dir.glob("*/*/arm_eval.json")):
        try:
            data = json.loads(eval_path.read_text("utf-8"))
        except Exception:
            continue
        proto = str(data.get("protocol", eval_path.parents[1].name))
        arm = str(data.get("arm", ""))
        seed = int(data.get("seed", 0))
        if not arm:
            continue
        collected.setdefault(proto, {}).setdefault(arm, {})[seed] = data
    return collected


def _write_summary_and_report(
    out_dir: Path,
    collected: Mapping[str, Mapping[str, Mapping[int, Dict[str, Any]]]],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary: Dict[str, Any] = {"protocols": {}}
    lines: List[str] = [
        "# Step 3 Multi-Seed IEEE Paper Benchmark Report",
        "",
        "Evaluation locked with Step 2 clean settings (`border_margin_px=7`, `detrend_l2` alongside `maha`, per-scan unsupervised Otsu `operating_pod_otsu`, FM38 pair-stratified subsampling).",
        "",
    ]

    for proto in ALL_PROTOCOLS:
        if proto not in collected:
            continue
        proto_arms = collected[proto]
        summary["protocols"][proto] = {}
        first_res = next(iter(next(iter(proto_arms.values())).values()))
        lines.append(
            f"## Protocol: `{proto}` ({first_res.get('n_train')}+{first_res.get('n_val')} base -> {first_res.get('n_test')} test)"
        )
        lines.append("")
        lines.append(
            "| Arm | Seeds | Detrend PixAUC | Detrend ObjAP | Detrend FROC | Detrend Rivet | "
            "LP PixAUC | LP ObjAP | LP Val-POD | LP Otsu-POD | LP Otsu-FP | Size D R² | Depth R² | Top-1 | Top-5 |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

        for arm in ALL_ARMS:
            if arm not in proto_arms:
                continue
            seeds_sorted = sorted(proto_arms[arm].keys())
            flats = [_extract_flat_metrics(proto_arms[arm][s]) for s in seeds_sorted]
            agg: Dict[str, Any] = {"seeds": seeds_sorted, "metrics": {}}
            for mk in flats[0].keys():
                vals = [f[mk] for f in flats if f[mk] is not None and np.isfinite(f[mk])]
                agg["metrics"][mk] = {
                    "mean": round(float(np.mean(vals)), 4) if vals else None,
                    "std": round(float(np.std(vals)), 4) if len(vals) > 1 else (0.0 if vals else None),
                    "per_seed": {str(s): f[mk] for s, f in zip(seeds_sorted, flats)},
                }
            summary["protocols"][proto][arm] = agg

            lines.append(
                f"| `{arm}` | {','.join(str(s) for s in seeds_sorted)} | "
                f"{_fmt_ms([f['det_pix_auc'] for f in flats])} | "
                f"{_fmt_ms([f['det_obj_ap'] for f in flats])} | "
                f"{_fmt_ms([f['det_froc'] for f in flats])} | "
                f"{_fmt_ms([f['det_rivet_auc'] for f in flats])} | "
                f"{_fmt_ms([f['lp_pix_auc'] for f in flats])} | "
                f"{_fmt_ms([f['lp_obj_ap'] for f in flats])} | "
                f"{_fmt_ms([f['lp_val_pod'] for f in flats])} | "
                f"{_fmt_ms([f['lp_otsu_pod'] for f in flats])} | "
                f"{_fmt_ms([f['lp_otsu_fp'] for f in flats])} | "
                f"{_fmt_ms([f['size_d_r2'] for f in flats], signed=True)} | "
                f"{_fmt_ms([f['depth_r2'] for f in flats], signed=True)} | "
                f"{_fmt_ms([f['top1'] for f in flats])} | "
                f"{_fmt_ms([f['top5'] for f in flats])} |"
            )

        lines.append("")
        lines.append("### Axis Breakdown (`Detrend-L2 PixAUC` / `LP PixAUC`)")
        lines.append("")
        lines.append("| Arm | TMR (Det / LP) | Chirp (Det / LP) | z2 (Det / LP) | Corrosion (Det / LP) | Rivet_v2 (Det / LP) |")
        lines.append("|---|---|---|---|---|---|")
        for arm in ALL_ARMS:
            if arm not in proto_arms:
                continue
            seeds_sorted = sorted(proto_arms[arm].keys())
            flats = [_extract_flat_metrics(proto_arms[arm][s]) for s in seeds_sorted]
            lines.append(
                f"| `{arm}` | "
                f"{_fmt_ms([f['det_tmr_auc'] for f in flats])} / {_fmt_ms([f['lp_tmr_auc'] for f in flats])} | "
                f"{_fmt_ms([f['det_chirp_auc'] for f in flats])} / {_fmt_ms([f['lp_chirp_auc'] for f in flats])} | "
                f"{_fmt_ms([f['det_z2_auc'] for f in flats])} / {_fmt_ms([f['lp_z2_auc'] for f in flats])} | "
                f"{_fmt_ms([f['det_corr_auc'] for f in flats])} / {_fmt_ms([f['lp_corr_auc'] for f in flats])} | "
                f"{_fmt_ms([f['det_rivet_v2_auc'] for f in flats])} / {_fmt_ms([f['lp_rivet_v2_auc'] for f in flats])} |"
            )

        # Direct paired comparison: arm2 vs arm3
        if "arm2_opt1h_cross_cond" in proto_arms and "arm3_opt1h_opt3_factorized" in proto_arms:
            common_seeds = sorted(
                set(proto_arms["arm2_opt1h_cross_cond"].keys())
                & set(proto_arms["arm3_opt1h_opt3_factorized"].keys())
            )
            if common_seeds:
                lines.append("")
                lines.append("### Paired Delta: `arm2_opt1h_cross_cond` minus `arm3_opt1h_opt3_factorized`")
                lines.append("")
                lines.append("| Seed | Δ Detrend ObjAP | Δ Detrend PixAUC | Δ Size D R² | Δ Depth R² | Δ Top-1 | Δ Top-5 | Δ LP ObjAP |")
                lines.append("|---|---|---|---|---|---|---|---|")
                deltas: Dict[str, List[float]] = {
                    k: [] for k in ("det_obj_ap", "det_pix_auc", "size_d_r2", "depth_r2", "top1", "top5", "lp_obj_ap")
                }
                for s in common_seeds:
                    f2 = _extract_flat_metrics(proto_arms["arm2_opt1h_cross_cond"][s])
                    f3 = _extract_flat_metrics(proto_arms["arm3_opt1h_opt3_factorized"][s])
                    row_cells: List[str] = [str(s)]
                    for k in deltas:
                        if f2[k] is not None and f3[k] is not None:
                            d = float(f2[k]) - float(f3[k])
                            deltas[k].append(d)
                            row_cells.append(f"{d:+.4f}")
                        else:
                            row_cells.append("NA")
                    lines.append("| " + " | ".join(row_cells) + " |")
                lines.append(
                    "| **Mean ± Std** | "
                    + " | ".join(_fmt_ms(deltas[k], signed=True) for k in deltas)
                    + " |"
                )
        lines.append("")

    (out_dir / "step3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out_dir / "step3_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 3 Multi-Seed IEEE Paper Benchmark Runner")
    parser.add_argument("--data_dir", type=str, default="data")
    parser.add_argument("--out_dir", type=str, default="experiments/cross_condition/runs/step3_multiseed_benchmark")
    parser.add_argument("--sync_dir", type=str, default=None, help="Optional mirror directory (e.g. Google Drive) synced after each arm/seed")
    parser.add_argument("--protocols", nargs="+", default=list(ALL_PROTOCOLS), choices=list(ALL_PROTOCOLS))
    parser.add_argument("--arms", nargs="+", default=list(ALL_ARMS), choices=list(ALL_ARMS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--grid_stride", type=int, default=2)
    parser.add_argument("--samples_per_epoch", type=int, default=16384)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--border_margin_px", type=int, default=7)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--skip_existing", action="store_true")
    parser.add_argument("--report_only", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    sync_dir = Path(args.sync_dir) if args.sync_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        collected = _load_all_existing_results(out_dir)
        _write_summary_and_report(out_dir, collected)
        _sync_to_mirror(out_dir, sync_dir)
        print(f"[OK] Report regenerated at {out_dir / 'step3_report.md'}")
        return

    print(f"[LOAD] Loading all 81 C-scans from {args.data_dir} ...")
    cscans, metas = _load_all_81_cscans(args.data_dir)
    all_files = sorted(cscans.keys())
    gt_masks = load_ground_truth_masks(args.data_dir)
    cad_configs = {
        "Corrosion": json.loads((Path(args.data_dir) / "ground_truth/corrosion/corrosion_flaws_config.json").read_text("utf-8")),
        "Rivet_v1": json.loads((Path(args.data_dir) / "ground_truth/rivet_v1/rivet_v1_flaws_config.json").read_text("utf-8")),
        "Rivet_v2": json.loads((Path(args.data_dir) / "ground_truth/rivet_v2/rivet_v2_flaws_config.json").read_text("utf-8")),
    }

    collected = _load_all_existing_results(out_dir)

    for protocol in args.protocols:
        splits = get_canonical_train_val_test_splits(all_files, split_mode=protocol, seed=42)
        print(
            f"\n{'=' * 72}\n"
            f"[PROTOCOL] {protocol}: train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}\n"
            f"{'=' * 72}"
        )
        for seed in args.seeds:
            for arm_name in args.arms:
                res = _train_and_eval_arm_seed(
                    protocol=protocol,
                    arm_name=arm_name,
                    seed=seed,
                    cscans=cscans,
                    metas=metas,
                    gt_masks=gt_masks,
                    cad_configs=cad_configs,
                    splits=splits,
                    data_dir=args.data_dir,
                    out_dir=out_dir,
                    epochs=args.epochs,
                    grid_stride=args.grid_stride,
                    samples_per_epoch=args.samples_per_epoch,
                    batch_size=args.batch_size,
                    border_margin_px=args.border_margin_px,
                    device_str=args.device,
                    skip_existing=args.skip_existing,
                )
                collected.setdefault(protocol, {}).setdefault(arm_name, {})[int(seed)] = res
                _write_summary_and_report(out_dir, collected)
                rel_run = Path(protocol) / f"{arm_name}_seed{seed}"
                _sync_to_mirror(out_dir, sync_dir, rel_subdirs=(rel_run,))
                print(
                    f"[DONE] {protocol} | {arm_name} | seed={seed} | "
                    f"total={res['timing_sec']['total']:.1f}s"
                    + (f" | synced -> {sync_dir}" if sync_dir else "")
                )

    print(f"\n[ALL DONE] Summary: {out_dir / 'step3_summary.json'} | Report: {out_dir / 'step3_report.md'}")


if __name__ == "__main__":
    main()
