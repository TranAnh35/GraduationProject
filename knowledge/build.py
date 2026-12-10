"""Build the cross_condition knowledge graph SQLite from run artifacts.

Numbers are parsed ONLY from files under experiments/cross_condition/runs/:
  config.json, git_info.json, metrics_epoch.csv,
  evaluation_results/master_benchmark_summary.json,
  evaluation_results/master_benchmark_metrics.csv,
  diagnose_readouts_v{5,4,3,}/readout_diagnostics.csv (v5 preferred; adds P1u_trim_s2),
  evaluation_results/diagnose_readouts/readout_diagnostics.csv (legacy v2).

Causal layer (hypotheses, failures, invariants, verdicts, edges) is loaded
from seed_causal.json (human-curated, rationale+source required).

Usage (CPU-only, rerun any time; exp53/54 get picked up once finished), from the repo root:
  python -m knowledge.build --db knowledge/graph.sqlite
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.pipeline.progress import progress  # noqa: E402
from knowledge.schema import DDL  # noqa: E402


PIPELINE_V3_DDL = """
-- Dedicated Relational Tables for Pipeline V3 (Preserving Legacy graph.sqlite tables)
CREATE TABLE IF NOT EXISTS pipeline_v3_runs(
    run_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    job_id TEXT NOT NULL,
    protocol TEXT NOT NULL,
    representation TEXT NOT NULL,
    algorithm TEXT NOT NULL,
    seed INTEGER NOT NULL,
    mode TEXT NOT NULL,
    profile TEXT DEFAULT 'reuse_historical_v3',
    status TEXT NOT NULL,
    raw_lp_auc REAL,
    raw_lp_ap REAL,
    raw_lp_cnr REAL,
    tta_lp_auc REAL,
    tta_lp_ap REAL,
    tta_lp_cnr REAL,
    maha_auc REAL,
    maha_ap REAL,
    maha_cnr REAL,
    corrosion_sizing_r2 REAL,
    corrosion_sizing_mae_mm REAL,
    froc_1_0_fp REAL,
    object_ap REAL,
    object_f1 REAL,
    manifest_path TEXT,
    commit_hash TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_v3_metrics(
    metric_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    value REAL NOT NULL,
    split TEXT DEFAULT 'test',
    slice_axis TEXT DEFAULT 'all',
    slice_level TEXT DEFAULT 'all',
    readout TEXT DEFAULT '',
    source_file TEXT,
    commit_hash TEXT,
    FOREIGN KEY(run_id) REFERENCES pipeline_v3_runs(run_id)
);

CREATE TABLE IF NOT EXISTS pipeline_v3_slices(
    slice_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    slice_axis TEXT NOT NULL,
    slice_level TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    mean_value REAL NOT NULL,
    count INTEGER DEFAULT 1,
    source_file TEXT,
    FOREIGN KEY(run_id) REFERENCES pipeline_v3_runs(run_id)
);

CREATE TABLE IF NOT EXISTS pipeline_v3_paired_deltas(
    delta_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    comparison TEXT NOT NULL,
    protocol TEXT NOT NULL,
    mode TEXT NOT NULL,
    baseline TEXT NOT NULL,
    target TEXT NOT NULL,
    metric TEXT NOT NULL,
    delta_value REAL NOT NULL,
    is_negative_transfer INTEGER DEFAULT 0,
    source_file TEXT
);

CREATE INDEX IF NOT EXISTS idx_v3_runs_query ON pipeline_v3_runs(protocol, representation, algorithm, mode);
CREATE INDEX IF NOT EXISTS idx_v3_metrics_lookup ON pipeline_v3_metrics(run_id, metric_name);
CREATE INDEX IF NOT EXISTS idx_v3_slices_axis ON pipeline_v3_slices(slice_axis, slice_level);
"""


PIPELINE_V4_DDL = """
CREATE TABLE IF NOT EXISTS pipeline_v4_campaigns(
    campaign_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,
    requested_config_fingerprint TEXT,
    source_identity TEXT,
    git_commit TEXT,
    expected_training_phases INTEGER,
    completed_training_phases INTEGER,
    expected_final_states INTEGER,
    completed_final_states INTEGER,
    expected_prediction_cells INTEGER,
    completed_prediction_cells INTEGER,
    expected_scan_predictions INTEGER,
    completed_scan_predictions INTEGER,
    source_path TEXT NOT NULL,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_v4_runs(
    run_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    job_key TEXT NOT NULL,
    phase TEXT NOT NULL,
    study_id TEXT,
    arm_id TEXT,
    source_group_id TEXT,
    family_id TEXT,
    cohort_id TEXT,
    algorithm TEXT,
    downstream_seed INTEGER,
    status TEXT NOT NULL,
    model_state_sha256 TEXT,
    source_only_twin_state_sha256 TEXT,
    receipt_path TEXT,
    commit_hash TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_v4_predictions(
    prediction_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    study_id TEXT,
    arm_id TEXT,
    source_group_id TEXT,
    family_id TEXT,
    cohort_id TEXT,
    algorithm TEXT,
    downstream_seed INTEGER,
    scan_id TEXT NOT NULL,
    target_role TEXT,
    model_state_sha256 TEXT,
    source_only_twin_state_sha256 TEXT,
    manifest_path TEXT NOT NULL,
    manifest_sha256 TEXT NOT NULL,
    probability_map_sha256 TEXT,
    status TEXT NOT NULL,
    commit_hash TEXT
);

CREATE TABLE IF NOT EXISTS pipeline_v4_metrics(
    metric_id TEXT PRIMARY KEY,
    campaign_id TEXT NOT NULL,
    run_id TEXT,
    prediction_id TEXT,
    metric_scope TEXT NOT NULL,
    study_id TEXT,
    arm_id TEXT,
    source_group_id TEXT,
    family_id TEXT,
    cohort_id TEXT,
    algorithm TEXT,
    downstream_seed INTEGER,
    scan_id TEXT,
    split TEXT,
    panel TEXT,
    metric_name TEXT NOT NULL,
    value REAL NOT NULL,
    source_file TEXT NOT NULL,
    commit_hash TEXT,
    extra_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_v4_runs_campaign ON pipeline_v4_runs(campaign_id, family_id, algorithm);
CREATE INDEX IF NOT EXISTS idx_v4_predictions_cell ON pipeline_v4_predictions(campaign_id, study_id, arm_id, family_id, algorithm);
CREATE INDEX IF NOT EXISTS idx_v4_metrics_identity ON pipeline_v4_metrics(campaign_id, metric_scope, metric_name, arm_id, family_id, algorithm);
"""



def upsert_node(cur, nid, ntype, label, attrs=None, source="", commit=""):
    cur.execute(
        "INSERT INTO nodes(id,type,label,attrs,source,commit_hash) VALUES(?,?,?,?,?,?) "
        "ON CONFLICT(id) DO UPDATE SET type=excluded.type, label=excluded.label, "
        "attrs=excluded.attrs, source=excluded.source, commit_hash=excluded.commit_hash",
        (nid, ntype, label, json.dumps(attrs or {}, ensure_ascii=False), source, commit),
    )


def add_edge(cur, src, dst, rel, rationale="", source="", author="curator", commit=""):
    cur.execute(
        "INSERT INTO edges(src,dst,rel,rationale,source,author,commit_hash) VALUES(?,?,?,?,?,?,?) "
        "ON CONFLICT(src,dst,rel) DO UPDATE SET rationale=excluded.rationale, "
        "source=excluded.source, author=excluded.author, commit_hash=excluded.commit_hash",
        (src, dst, rel, rationale, source, author, commit),
    )


def read_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fnum(v):
    try:
        x = float(v)
        return x if x == x else None
    except (TypeError, ValueError):
        return None


def parse_training_metrics(run_dir):
    """metrics_epoch.csv -> {epochs, max_val_auc(+epoch), final_rank}."""
    p = os.path.join(run_dir, "metrics_epoch.csv")
    if not os.path.exists(p):
        return {}
    epochs, best_auc, best_ep, final_rank = 0, None, None, None
    try:
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                epochs += 1
                a = fnum(row.get("val_auc"))
                if a is not None and (best_auc is None or a > best_auc):
                    best_auc, best_ep = a, fnum(row.get("epoch"))
                r = fnum(row.get("effective_rank"))
                if r is not None:
                    final_rank = r
    except OSError:
        return {}
    return {"epochs": epochs, "telemetry_val_auc_max": best_auc,
            "telemetry_val_auc_epoch": best_ep, "final_effective_rank": final_rank}


def parse_suite_metrics(run_dir):
    """master_benchmark_summary.json + per-file metrics.csv -> metric records.

    Returns list of (metric_id_suffix, name, value, split, slice, readout).
    """
    recs = []
    summary_path = os.path.join(run_dir, "evaluation_results", "master_benchmark_summary.json")
    if not os.path.exists(summary_path):
        summary_path = os.path.join(run_dir, "master_benchmark_summary.json")
    s = read_json(summary_path)
    if s:
        # 1. Legacy suite format (by_split, by_sensor)
        for split, blk in (s.get("by_split") or {}).items():
            for key in ("linear_probe_auc_mean", "linear_probe_ap_mean",
                        "mahalanobis_auc_mean", "cnr_mean",
                        "segmentation_iou_mean", "segmentation_dice_mean"):
                v = blk.get(key)
                if v is not None:
                    recs.append((f"suite:{split}:{key}", key, float(v), split, "all", "suite"))
        for sensor, blk in (s.get("by_sensor") or {}).items():
            v = blk.get("linear_probe_auc_mean")
            if v is not None:
                recs.append((f"suite:all:sensor:{sensor}:lp_auc", "linear_probe_auc_mean",
                             float(v), "all", sensor, "suite"))

        # 2. Protocol benchmark format (representation_performance, by_*_test, paired_deltas)
        reps = s.get("representation_performance") or s.get("representations") or {}
        for rep_name, rdata in reps.items():
            if isinstance(rdata, dict):
                # Flat or nested structure
                for k, v in rdata.items():
                    if isinstance(v, dict):
                        for split, sdata in v.items():
                            if isinstance(sdata, dict):
                                for mname, mval in sdata.items():
                                    val = fnum(mval)
                                    if val is not None:
                                        sfx = f"proto:{rep_name}:{k}:{split}:{mname}"
                                        recs.append((sfx, mname, val, split, "all", f"{rep_name}_{k}"))
                    else:
                        val = fnum(v)
                        if val is not None:
                            sfx = f"proto:{rep_name}:test:{k}"
                            recs.append((sfx, k, val, "test", "all", rep_name))

        # Per-axis breakdowns
        for axis_key in ("sensor", "waveform", "liftoff", "specimen"):
            axis_data = s.get(f"by_{axis_key}_test") or s.get(f"by_{axis_key}") or {}
            for level, ldata in axis_data.items():
                if isinstance(ldata, dict):
                    for mname, mval in ldata.items():
                        val = fnum(mval)
                        if val is not None:
                            sfx = f"proto:axis:{axis_key}:{level}:{mname}"
                            recs.append((sfx, mname, val, "test", level, f"axis_{axis_key}"))

        per_axis = s.get("per_axis_breakdown") or {}
        for axis_name, axis_data in per_axis.items():
            axis_key = axis_name.replace("by_", "").replace("_test", "")
            for rep_name, rep_axis in (axis_data or {}).items():
                for level, ldata in (rep_axis or {}).items():
                    if isinstance(ldata, dict):
                        for mname, mval in ldata.items():
                            val = fnum(mval)
                            if val is not None:
                                sfx = f"proto:{rep_name}:axis:{axis_key}:{level}:{mname}"
                                recs.append((sfx, mname, val, "test", level, f"{rep_name}_axis"))

        paired = s.get("paired_deltas") or s.get("paired_comparisons") or {}
        for comp_name, cdata in paired.items():
            if isinstance(cdata, dict):
                for mname, mval in cdata.items():
                    val = fnum(mval)
                    if val is not None:
                        sfx = f"proto:paired:{comp_name}:{mname}"
                        recs.append((sfx, mname, val, "test", "all", "paired"))

    mp = os.path.join(run_dir, "evaluation_results", "master_benchmark_metrics.csv")
    if not os.path.exists(mp):
        mp = os.path.join(run_dir, "master_benchmark_metrics.csv")
    if os.path.exists(mp):
        try:
            with open(mp, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            test = [r for r in rows if r.get("split") == "test"]
            sensors = sorted({r.get("sensor", "?") for r in test})
            for sensor in sensors:
                vals = [fnum(r.get("linear_probe_auc")) for r in test if r.get("sensor") == sensor]
                m = mean(vals)
                if m is not None:
                    recs.append((f"suite:test:sensor:{sensor}:lp_auc", "linear_probe_auc_mean",
                                 m, "test", sensor, "suite"))
        except OSError:
            pass
    return recs


def parse_wo_benchmark_metrics(run_dir, run_id):
    """Parses WO master_benchmark_metrics.csv containing per-scan representation records.
    Returns list of (metric_id_suffix, name, value, split, slice, readout, path, attrs).
    """
    candidates = [
        os.path.join(run_dir, "master_benchmark_metrics.csv"),
        os.path.join(run_dir, "benchmarks", "master_benchmark_metrics.csv"),
        os.path.join(run_dir, "evaluation_results", "master_benchmark_metrics.csv"),
    ]
    csv_path = None
    for c in candidates:
        if os.path.exists(c):
            csv_path = c
            break
    if not csv_path:
        return []

    try:
        with open(csv_path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            fieldnames = set(reader.fieldnames or [])
            if "representation" not in fieldnames or "raw_lr_auc" not in fieldnames:
                return []  # Not a WO schema CSV
            rows = list(reader)
    except OSError:
        return []

    recs = []
    metric_cols = [
        "raw_lr_auc", "raw_lr_ap", "whitened_lr_auc", "whitened_lr_ap",
        "medcenter_lr_auc", "medcenter_lr_ap", "unsup_maha_auc", "unsup_maha_ap", "unsup_maha_cnr",
        "operational_recall_at_val_tau", "operational_fpr_at_val_tau", "operational_precision_at_val_tau",
        "operational_iou_at_val_tau", "roc_recall_at_fpr1_whitened", "roc_recall_at_fpr5_whitened",
        "cad_sizing_mae_mm", "cad_sizing_r2", "source_const_mean_mae_mm", "source_const_mean_r2",
        "source_const_median_mae_mm", "source_const_median_r2",
        "source_const_pixel_mean_mae_mm", "source_const_pixel_median_mae_mm",
        "source_const_object_mean_mae_mm", "source_const_object_median_mae_mm",
    ]

    for r in rows:
        rep = r.get("representation", "unknown")
        s = r.get("seed", "0")
        fn = r.get("file", "unknown")
        specimen = r.get("specimen", "all")
        sensor = r.get("sensor", "all")
        waveform = r.get("waveform", "all")
        liftoff = r.get("liftoff", "all")

        for col in metric_cols:
            val = fnum(r.get(col))
            if val is not None:
                sfx = f"wo_scan:{rep}:s{s}:{fn}:{col}"
                extra_attrs = {
                    "file": fn,
                    "seed": int(s) if s.isdigit() else s,
                    "representation": rep,
                    "specimen": specimen,
                    "sensor": sensor,
                    "waveform": waveform,
                    "liftoff": liftoff,
                    "metric_name": col,
                }
                recs.append((sfx, col, val, "test", sensor, rep, csv_path, extra_attrs))

    return recs


def parse_audit_metrics(run_dir):
    """audit_results.json -> list of (metric_id_suffix, name, value, split, slice, readout, path)."""
    candidates = [
        os.path.join(run_dir, "audit_results.json"),
        os.path.join(run_dir, "audits", "audit_results.json"),
        os.path.join(run_dir, "..", "audits", "audit_results.json"),
    ]
    audit_path = None
    for c in candidates:
        if os.path.exists(c):
            audit_path = c
            break
    if not audit_path:
        return []
    s = read_json(audit_path) or {}
    audits = s.get("audits", {})
    recs = []

    # R2a
    r2a = audits.get("R2a_mask_dependence", {})
    if r2a:
        for k in ("amplitude_dependent_masks", "sign_dependent_masks",
                  "mean_amplitude_delta_center_hidden", "mean_sign_delta_center_hidden"):
            v = fnum(r2a.get(k))
            if v is not None:
                recs.append((f"audit:r2a:{k}", k, v, "test", "all", "audit_r2a", audit_path))

    # R2b
    r2b = audits.get("R2b_center_vs_context", {})
    if r2b:
        for k in ("center_only_auc_mean", "context_only_auc_mean", "concat_auc_mean",
                  "delta_concat_minus_center", "delta_concat_minus_context",
                  "concat_vs_center_win_rate", "concat_vs_context_win_rate"):
            v = fnum(r2b.get(k))
            if v is not None:
                recs.append((f"audit:r2b:{k}", k, v, "test", "all", "audit_r2b", audit_path))

    # R2c
    r2c = audits.get("R2c_condition_token", {})
    if r2c:
        tpl = r2c.get("target_prediction_loss", {})
        for k in ("matched_condition_loss", "zero_condition_loss", "bypass_none_loss",
                  "donor_same_specimen_loss_mean", "donor_diff_specimen_loss_mean"):
            v = fnum(tpl.get(k))
            if v is not None:
                recs.append((f"audit:r2c:target_loss:{k}", k, v, "test", "all", "audit_r2c", audit_path))
        ord_data = r2c.get("output_representation_distance", {})
        for k in ("distance_matched_vs_zero", "distance_matched_vs_bypass",
                  "distance_matched_vs_donor_same_specimen", "distance_matched_vs_donor_diff_specimen"):
            v = fnum(ord_data.get(k))
            if v is not None:
                recs.append((f"audit:r2c:rep_dist:{k}", k, v, "test", "all", "audit_r2c", audit_path))

    # R2d
    r2d = audits.get("R2d_spatial_shortcut_and_cad_prior", {})
    if r2d:
        for k in ("spatial_variance_ratio", "variance_across_16_masks_on_constant_patch",
                  "oracle_cad_lattice_auc"):
            v = fnum(r2d.get(k))
            if v is not None:
                recs.append((f"audit:r2d:{k}", k, v, "test", "all", "audit_r2d", audit_path))

    return recs


READOUT_CANDIDATES = [
    ("diagnose_readouts_v6", "v6"),
    ("diagnose_readouts_v5", "v5"),
    ("diagnose_readouts_v4", "v4"),
    ("diagnose_readouts_v3", "v3"),
    ("evaluation_results/diagnose_readouts", "v2"),
]


def parse_readout_metrics(run_dir):
    """Best-available readout_diagnostics.csv -> mean AUC/AP per split (+test by sensor)."""
    for sub, ver in READOUT_CANDIDATES:
        p = os.path.join(run_dir, sub, "readout_diagnostics.csv")
        if os.path.exists(p):
            path, version = p, ver
            break
    else:
        return [], None, None
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    except OSError:
        return [], None, None
    if not rows:
        return [], None, None
    if version == "v2":
        if "auc_p1u_s5" in rows[0]:
            version = "v6"
        elif "auc_p1u_trim_s2" in rows[0]:
            version = "v5"
    cols = [c for c in rows[0].keys()
            if c.startswith("auc_") or c.startswith("ap_") or c in ("iou_otsu", "f1_otsu")]
    recs = []
    for split in ("train", "val", "test"):
        grp = [r for r in rows if r.get("split") == split] or rows
        for c in cols:
            m = mean([fnum(r.get(c)) for r in grp])
            if m is not None:
                recs.append((f"readout:{version}:{split}:{c}", c, m, split, "all", version))
    key_cols = [c for c in ("auc_raw", "auc_p1u", "auc_p1u_s5", "auc_p1u_maha", "auc_p1u_s2",
                            "auc_p1u_trim_s2", "auc_mlp_p1u_s2", "auc_p2", "auc_p3", "maha_auc")
                if c in (rows[0].keys() or [])]
    for sensor in sorted({r.get("sensor", "?") for r in rows if r.get("split") == "test"}):
        for c in key_cols:
            m = mean([fnum(r.get(c)) for r in rows
                      if r.get("split") == "test" and r.get("sensor") == sensor])
            if m is not None:
                recs.append((f"readout:{version}:test:sensor:{sensor}:{c}", c, m,
                             "test", sensor, version))
    return recs, version, path


def resolve_repo_path(p, must_exist=False):
    if not p:
        return p
    if os.path.isabs(p):
        return p
    if os.path.exists(p):
        return os.path.abspath(p)
    cand = os.path.join(ROOT_DIR, p)
    if os.path.exists(cand):
        return os.path.abspath(cand)
    p_fwd = p.replace("\\", "/")
    marker = "src/"
    if p_fwd.startswith(marker):
        rel = p_fwd[len(marker):]
        if os.path.exists(rel):
            return os.path.abspath(rel)
    return os.path.abspath(cand) if not must_exist else (os.path.abspath(cand) if os.path.exists(cand) else os.path.abspath(p))


def ingest_campaigns(cur):
    """Ingest locked full campaigns; smoke results never enter research evidence.

    Numeric sources remain master_benchmark_*.json/csv. Verdicts are deliberately
    left for review, never inferred from completion or a positive mean delta.
    """
    campaign_root = os.path.join(os.path.dirname(__file__), "..", "experiments", "campaigns")
    if not os.path.isdir(campaign_root):
        return 0
    count = 0
    for name in sorted(os.listdir(campaign_root)):
        directory = os.path.join(campaign_root, name)
        plan = read_json(os.path.join(directory, "plan.json"))
        if not plan or plan.get("profile") != "full" or name.startswith("_"):
            continue
        git = read_json(os.path.join(directory, "git_info.json")) or {}
        rid = f"campaign:{name}"
        upsert_node(cur, rid, "Run", name, {"status": "CAMPAIGN_NEEDS_REVIEW",
            "fingerprint": plan.get("fingerprint"), "config": plan.get("settings", {})},
            source=os.path.join(directory, "plan.json"), commit=git.get("commit", ""))
        for job in plan.get("jobs", []):
            if job.get("kind") != "evaluate":
                continue
            jdir = os.path.join(directory, "jobs", job["id"])
            result = read_json(os.path.join(jdir, "result.json"))
            summary_path = os.path.join(jdir, "master_benchmark_summary.json")
            summary = read_json(summary_path)
            if not result or not result.get("complete") or not summary:
                continue
            aid = f"artifact:{rid}:{job['id']}"
            upsert_node(cur, aid, "Artifact", job["id"], job, source=summary_path,
                        commit=git.get("commit", ""))
            for metric in ("macro_ap", "macro_auc"):
                value = fnum(summary.get(metric))
                if value is None:
                    continue
                mid = f"metric:{rid}:{job['id']}:{metric}"
                upsert_node(cur, mid, "Metric", f"{job['id']} {metric}={value:.4f}",
                    {"value": value, "metric": metric, "split": "test", "slice": job["scenario"],
                     "readout": job["arm"], "representation": job["representation"], "seed": job["seed"]},
                    source=summary_path, commit=git.get("commit", ""))
                add_edge(cur, mid, aid, "MEASURED_ON", "parsed campaign artifact", summary_path)
                add_edge(cur, rid, mid, "EVALUATED_WITH", "campaign test score; verdict pending", summary_path)
                count += 1
    return count


def _extract_part(s, candidates):
    for c in candidates:
        if c in s:
            return c
    return None


def _extract_seed(s):
    parts = s.split("_")
    for p in parts:
        if p.startswith("s") and p[1:].isdigit():
            return int(p[1:])
    return 0


def _verified_pipeline_job_receipt(job_dir, job_id):
    """Return a completed S10 receipt only when every declared artifact is intact."""
    job_dir = Path(job_dir).resolve()
    receipt_candidates = (
        job_dir / f"job_receipt_{job_id}.json",
        job_dir / "receipt.json",
    )
    receipt_path = next((path for path in receipt_candidates if path.is_file()), None)
    if receipt_path is None:
        return None

    receipt = read_json(str(receipt_path))
    if not isinstance(receipt, dict):
        return None
    if receipt.get("job_id") != job_id:
        return None
    if str(receipt.get("stage", "")).lower() not in ("s10_evaluation", "s10"):
        return None
    if str(receipt.get("state", receipt.get("status", ""))).upper() not in ("COMPLETE", "COMPLETED"):
        return None
    try:
        if int(receipt.get("exit_code", -1)) != 0:
            return None
    except (TypeError, ValueError):
        return None
    if receipt.get("scientific_status") not in ("MAIN_TABLE_ELIGIBLE", "SCOPE_VALID", "EXPLORATORY"):
        return None

    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict) or not artifacts:
        return None
    verified_names = set()
    for rel_name, metadata in artifacts.items():
        if not isinstance(rel_name, str) or not rel_name:
            return None
        relative_path = Path(rel_name)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            return None
        artifact_path = (job_dir / relative_path).resolve()
        try:
            artifact_path.relative_to(job_dir)
        except ValueError:
            return None
        if not artifact_path.is_file():
            return None
        expected_sha = metadata.get("sha256") if isinstance(metadata, dict) else metadata
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            return None
        if any(char not in "0123456789abcdefABCDEF" for char in expected_sha):
            return None
        digest = hashlib.sha256()
        try:
            with artifact_path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError:
            return None
        if digest.hexdigest().lower() != expected_sha.lower():
            return None
        verified_names.add(relative_path.as_posix())

    evaluation_artifacts = {"eval_results.json", "metrics.json", "summary.json", "per_scan_metrics.csv"}
    if not verified_names.intersection(evaluation_artifacts):
        return None
    return receipt_path, receipt


def _metadata_marks_smoke(value):
    """Recognize smoke markers in campaign/config/evaluation metadata recursively."""
    if isinstance(value, dict):
        for key, child in value.items():
            key_norm = str(key).strip().lower()
            if key_norm in ("smoke", "is_smoke", "smoke_test") and child is True:
                return True
            if key_norm in ("profile", "profile_name", "campaign_profile") and "smoke" in str(child).lower():
                return True
            if _metadata_marks_smoke(child):
                return True
    elif isinstance(value, (list, tuple)):
        return any(_metadata_marks_smoke(child) for child in value)
    return False


def _campaign_is_smoke(campaign_path):
    campaign_path = Path(campaign_path).resolve()
    if any("smoke" in part.lower() for part in campaign_path.parts):
        return True
    if (campaign_path / ".pipeline_v3_smoke_root").exists():
        return True
    metadata_paths = [
        campaign_path / filename
        for filename in ("plan.json", "effective_plan.json", "staging_plan.json", "config.json", "summary_metrics.json")
    ]
    metadata_paths.append(campaign_path / "results" / "summary_metrics.json")
    for metadata_path in metadata_paths:
        metadata = read_json(str(metadata_path))
        if isinstance(metadata, dict) and _metadata_marks_smoke(metadata):
            return True
    return False


def _campaign_has_smoke_profile_job(jobs_dir):
    jobs_dir = Path(jobs_dir)
    if not jobs_dir.is_dir():
        return False
    for job_dir in jobs_dir.iterdir():
        if not job_dir.is_dir():
            continue
        for filename in ("eval_results.json", "metrics.json", "summary.json"):
            data = read_json(str(job_dir / filename))
            if isinstance(data, dict) and _metadata_marks_smoke(data.get("metadata", {})):
                return True
        for filename in (f"job_receipt_{job_dir.name}.json", "receipt.json"):
            receipt = read_json(str(job_dir / filename))
            if isinstance(receipt, dict) and _metadata_marks_smoke(receipt.get("metrics_summary", {})):
                return True
    return False


def ingest_pipeline_v3_campaign(cur, campaign_dir, commit_hash=""):
    """Ingest a single Pipeline V3 execution directory into SQLite.
    
    Returns counts of ingested runs, metrics, and slices.
    """
    counts = {"runs": 0, "metrics": 0, "slices": 0, "deltas": 0}
    c_path = Path(campaign_dir).resolve()
    if _campaign_is_smoke(c_path):
        return counts
    campaign_id = c_path.name
    results_dir = c_path / "results"
    jobs_dir = c_path / "jobs"

    # Git commit resolution
    git_info = read_json(str(c_path / "git_info.json")) or {}
    commit = commit_hash or git_info.get("commit", "")

    # 1. Ingest from results/summary_metrics.json if generated by report_v3
    summary_path = results_dir / "summary_metrics.json"
    if not summary_path.exists():
        summary_path = c_path / "summary_metrics.json"

    summary_data = read_json(str(summary_path)) if summary_path.exists() else None

    # Paired deltas are aggregated at campaign level, so suppress them whenever
    # the campaign or any contributing job carries explicit smoke provenance.
    has_smoke_profile_job = _campaign_has_smoke_profile_job(jobs_dir)
    if (
        summary_data
        and not _metadata_marks_smoke(summary_data)
        and not has_smoke_profile_job
        and "paired_deltas" in summary_data
    ):
        for delta in summary_data.get("paired_deltas", []):
            comp = delta.get("comparison", "unknown")
            proto = delta.get("protocol", "all")
            mode = delta.get("mode", "all")
            base = delta.get("baseline", delta.get("baseline_name", "base"))
            tgt = delta.get("target", delta.get("target_name", "target"))
            for k, d_val in delta.items():
                if k.startswith("delta_") and d_val is not None:
                    m_name = k.replace("delta_", "")
                    is_neg = 1 if d_val < -0.01 else 0
                    delta_id = f"v3_delta:{campaign_id}:{proto}:{mode}:{base}_vs_{tgt}:{m_name}"
                    cur.execute(
                        "INSERT INTO pipeline_v3_paired_deltas(delta_id, campaign_id, comparison, protocol, mode, baseline, target, metric, delta_value, is_negative_transfer, source_file) "
                        "VALUES(?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(delta_id) DO UPDATE SET delta_value=excluded.delta_value, is_negative_transfer=excluded.is_negative_transfer",
                        (delta_id, campaign_id, comp, proto, mode, base, tgt, m_name, float(d_val), is_neg, str(summary_path)),
                    )
                    counts["deltas"] += 1

    # 2. Ingest Jobs from jobs/
    if jobs_dir.exists():
        for jdir in sorted(jobs_dir.iterdir()):
            if not jdir.is_dir():
                continue
            job_id = jdir.name

            # Enforce V27 Smoke Exclusion Contract: Never allow smoke jobs into research evidence
            if "smoke" in job_id.lower() or "smoke" in str(c_path).lower():
                continue

            verified_receipt = _verified_pipeline_job_receipt(jdir, job_id)
            if verified_receipt is None:
                continue
            receipt_path_obj, receipt = verified_receipt

            # Read job evaluation data
            eval_data = None
            for cand_name in ("eval_results.json", "metrics.json", "summary.json"):
                cand_path = jdir / cand_name
                if cand_path.exists():
                    eval_data = read_json(str(cand_path))
                    if eval_data:
                        break

            if _metadata_marks_smoke(eval_data):
                continue

            # If no eval_data, check per_scan_metrics.csv
            scan_csv_path = jdir / "per_scan_metrics.csv"
            has_scan_csv = scan_csv_path.exists()

            if not eval_data and not has_scan_csv:
                continue

            # Extract job metadata
            receipt_metrics = receipt.get("metrics_summary", {})
            receipt_metrics = receipt_metrics if isinstance(receipt_metrics, dict) else {}
            if _metadata_marks_smoke(receipt_metrics):
                continue
            meta = eval_data.get("metadata", {}) if isinstance(eval_data, dict) else {}
            meta = meta if isinstance(meta, dict) else {}
            if not meta:
                meta = receipt_metrics.get("metadata", {})
                meta = meta if isinstance(meta, dict) else {}
            split = meta.get("split", receipt_metrics.get("split"))
            split = str(split).strip().lower() if split is not None else ""
            evaluation_status = meta.get("status", receipt_metrics.get("evaluation_status"))
            evaluation_status = str(evaluation_status).strip().upper() if evaluation_status is not None else ""
            if split not in ("train", "val", "test") or evaluation_status not in ("EVALUATED", "COMPLETE", "COMPLETED"):
                continue
            proto = meta.get("protocol") or _extract_part(job_id, ["base16_to_cross", "base16_to_all65", "cross_to_all57", "stress_test"]) or "unknown"
            rep = meta.get("representation") or _extract_part(job_id, ["raw_signal", "frozen_jepa", "direct_coral_signal", "latent_coral_feature"]) or "unknown"
            algo = meta.get("algorithm") or _extract_part(job_id, ["source_only", "erm", "deep_coral", "dann", "cdan_multilinear"]) or "unknown"
            mode = meta.get("mode") or ("online_streaming" if "online" in job_id or "M1" in job_id else "offline_tta")
            seed = int(meta.get("seed", 0)) if str(meta.get("seed", "0")).isdigit() else _extract_seed(job_id)

            run_id = f"v3_run:{campaign_id}:{job_id}"
            run_node_id = run_id
            m_summary = eval_data.get("summary_metrics", eval_data) if isinstance(eval_data, dict) else receipt_metrics
            m_summary = m_summary if isinstance(m_summary, dict) else {}

            # Core scalar metrics
            raw_lp_auc = fnum(m_summary.get("raw_lp_auc"))
            raw_lp_ap = fnum(m_summary.get("raw_lp_ap"))
            raw_lp_cnr = fnum(m_summary.get("raw_lp_cnr"))
            tta_lp_auc = fnum(m_summary.get("tta_lp_auc"))
            tta_lp_ap = fnum(m_summary.get("tta_lp_ap"))
            tta_lp_cnr = fnum(m_summary.get("tta_lp_cnr"))
            maha_auc = fnum(m_summary.get("maha_auc"))
            maha_ap = fnum(m_summary.get("maha_ap"))
            maha_cnr = fnum(m_summary.get("maha_cnr"))
            corrosion_r2 = fnum(m_summary.get("corrosion_sizing_r2"))
            corrosion_mae = fnum(m_summary.get("corrosion_sizing_mae_mm"))
            froc_1_0 = fnum(m_summary.get("froc_1_0_fp"))
            obj_ap = fnum(m_summary.get("object_ap"))
            obj_f1 = fnum(m_summary.get("object_f1"))

            now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            receipt_path = str(receipt_path_obj)

            # A. Insert/Update pipeline_v3_runs
            cur.execute(
                "INSERT INTO pipeline_v3_runs("
                "run_id, campaign_id, job_id, protocol, representation, algorithm, seed, mode, profile, status, "
                "raw_lp_auc, raw_lp_ap, raw_lp_cnr, tta_lp_auc, tta_lp_ap, tta_lp_cnr, maha_auc, maha_ap, maha_cnr, "
                "corrosion_sizing_r2, corrosion_sizing_mae_mm, froc_1_0_fp, object_ap, object_f1, manifest_path, commit_hash, updated_at"
                ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "status=excluded.status, raw_lp_auc=excluded.raw_lp_auc, tta_lp_auc=excluded.tta_lp_auc, "
                "maha_auc=excluded.maha_auc, corrosion_sizing_r2=excluded.corrosion_sizing_r2, updated_at=excluded.updated_at",
                (
                    run_id, campaign_id, job_id, proto, rep, algo, seed, mode, "reuse_historical_v3", evaluation_status,
                    raw_lp_auc, raw_lp_ap, raw_lp_cnr, tta_lp_auc, tta_lp_ap, tta_lp_cnr, maha_auc, maha_ap, maha_cnr,
                    corrosion_r2, corrosion_mae, froc_1_0, obj_ap, obj_f1, receipt_path, commit, now_iso,
                ),
            )
            counts["runs"] += 1

            # B. Dual-Registration in Unified `nodes` & `edges` (Preserving Legacy schema)
            run_attrs = {
                "pipeline_version": "v3",
                "campaign_id": campaign_id,
                "job_id": job_id,
                "protocol": proto,
                "representation": rep,
                "algorithm": algo,
                "seed": seed,
                "mode": mode,
                "status": evaluation_status,
                "scientific_status": receipt.get("scientific_status"),
                "metrics": {
                    "tta_lp_auc": tta_lp_auc,
                    "raw_lp_auc": raw_lp_auc,
                    "maha_auc": maha_auc,
                    "corrosion_sizing_r2": corrosion_r2,
                },
            }
            upsert_node(
                cur,
                nid=run_node_id,
                ntype="Run",
                label=f"V3 {proto} {rep} {algo} s{seed} {mode}",
                attrs=run_attrs,
                source=receipt_path,
                commit=commit,
            )

            # C. Ingest Granular Metrics
            for m_name, m_val in m_summary.items():
                val = fnum(m_val)
                if val is None:
                    continue
                metric_key = f"metric:v3:{campaign_id}:{job_id}:{m_name}"
                cur.execute(
                    "INSERT INTO pipeline_v3_metrics(metric_id, run_id, metric_name, value, split, slice_axis, slice_level, readout, source_file, commit_hash) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?) ON CONFLICT(metric_id) DO UPDATE SET value=excluded.value",
                    (metric_key, run_id, m_name, val, split, "all", "all", mode, receipt_path, commit),
                )
                upsert_node(
                    cur,
                    nid=metric_key,
                    ntype="Metric",
                    label=f"V3 {job_id} {m_name}={val:.4f}",
                    attrs={"value": val, "metric": m_name, "split": split, "pipeline_version": "v3"},
                    source=receipt_path,
                    commit=commit,
                )
                add_edge(cur, run_node_id, metric_key, "EVALUATED_WITH", f"pipeline v3 {split} evaluation", receipt_path, commit=commit)
                counts["metrics"] += 1

            # D. Ingest Slices
            slice_data = eval_data.get("slice_breakdown", {}) if eval_data else {}
            for axis, levels in slice_data.items():
                for level, metrics_dict in levels.items():
                    for sm_name, sm_val in metrics_dict.items():
                        v = fnum(sm_val)
                        if v is not None:
                            slice_id = f"v3_slice:{campaign_id}:{job_id}:{axis}:{level}:{sm_name}"
                            cur.execute(
                                "INSERT INTO pipeline_v3_slices(slice_id, run_id, slice_axis, slice_level, metric_name, mean_value, count, source_file) "
                                "VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(slice_id) DO UPDATE SET mean_value=excluded.mean_value",
                                (slice_id, run_id, axis, level, sm_name, v, 1, receipt_path),
                            )
                            counts["slices"] += 1

            # E. Connect to Causal Knowledge Graph (Hypotheses & Failures)
            if algo in ("deep_coral", "dann", "cdan_multilinear"):
                add_edge(cur, run_node_id, "H16B", "TESTS", "UDA adaptation on scattering covariance", receipt_path, commit=commit)
            if "tmr" in job_id.lower() or rep == "frozen_jepa":
                add_edge(cur, run_node_id, "H16C", "TESTS", "Grounded condition evaluation on sensor transfer", receipt_path, commit=commit)
            if tta_lp_auc is not None and raw_lp_auc is not None:
                add_edge(cur, run_node_id, "H4", "TESTS", "Unsupervised calibration test", receipt_path, commit=commit)

    return counts


def _v4_file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _v4_identity_id(prefix, identity):
    raw = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    return f"{prefix}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"


def _v4_cohort(family):
    return {"direct": "direct", "jepa_restricted": "restricted", "jepa_full": "full"}.get(str(family), "unknown")


def _v4_upsert_metric(cur, *, campaign_id, metric_scope, metric_name, value, source_file,
                      commit_hash="", run_id=None, prediction_id=None, dimensions=None, extra=None):
    dimensions = dict(dimensions or {})
    identity = {
        "campaign_id": campaign_id, "metric_scope": metric_scope, "metric_name": metric_name,
        **{key: dimensions.get(key) for key in (
            "study_id", "arm_id", "source_group_id", "family_id", "algorithm",
            "downstream_seed", "scan_id", "split", "panel",
        )},
    }
    metric_id = _v4_identity_id("v4_metric", identity)
    cohort = dimensions.get("cohort_id") or _v4_cohort(dimensions.get("family_id"))
    extra_json = json.dumps(extra or {}, sort_keys=True, ensure_ascii=False, default=str)
    cur.execute(
        "INSERT INTO pipeline_v4_metrics(metric_id,campaign_id,run_id,prediction_id,metric_scope,"
        "study_id,arm_id,source_group_id,family_id,cohort_id,algorithm,downstream_seed,scan_id,split,panel,"
        "metric_name,value,source_file,commit_hash,extra_json) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(metric_id) DO UPDATE SET run_id=excluded.run_id,prediction_id=excluded.prediction_id,"
        "value=excluded.value,source_file=excluded.source_file,commit_hash=excluded.commit_hash,extra_json=excluded.extra_json",
        (metric_id, campaign_id, run_id, prediction_id, metric_scope,
         dimensions.get("study_id"), dimensions.get("arm_id"), dimensions.get("source_group_id"),
         dimensions.get("family_id"), cohort, dimensions.get("algorithm"),
         _optional_int(dimensions.get("downstream_seed")), dimensions.get("scan_id"),
         dimensions.get("split"), dimensions.get("panel"), str(metric_name), float(value),
         str(source_file), commit_hash, extra_json),
    )
    label = f"PECT {metric_scope} {metric_name}={float(value):.6g}"
    attrs = {**identity, "value": float(value), "cohort_id": cohort, "pipeline_version": "v4", **(extra or {})}
    upsert_node(cur, metric_id, "Metric", label, attrs, source=str(source_file), commit=commit_hash)
    if run_id:
        add_edge(cur, run_id, metric_id, "EVALUATED_WITH", f"PECT {metric_scope} metric", str(source_file), commit=commit_hash)
    if prediction_id:
        add_edge(cur, prediction_id, metric_id, "SCORED_WITH", f"PECT {metric_scope} metric", str(source_file), commit=commit_hash)
    return metric_id


def _optional_int(value):
    try:
        return int(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _v4_float(value):
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _looks_like_v4_campaign(path):
    path = Path(path)
    final = read_json(str(path / "final_receipt.json")) or {}
    return bool(
        (path / "effective_plan.json").is_file()
        or (path / "training_receipt.json").is_file()
        or (path / "main" / "report.json").is_file()
        or (isinstance(final, dict) and final.get("scope") == "MAIN")
    )


def ingest_pipeline_v4_campaign(cur, campaign_dir):
    """Idempotently ingest V4 campaign, exact model-state, prediction and metric provenance."""
    campaign = Path(campaign_dir).resolve()
    counts = {"campaigns": 0, "runs": 0, "model_states": 0, "predictions": 0, "bundles": 0, "metrics": 0,
              "artifact_errors": 0}
    if _campaign_is_smoke(campaign) or not _looks_like_v4_campaign(campaign):
        return counts

    campaign_id = campaign.name
    plan = read_json(str(campaign / "effective_plan.json")) or read_json(str(campaign / "staging_plan.json")) or {}
    preflight = read_json(str(campaign / "preflight_receipt.json")) or {}
    training = read_json(str(campaign / "training_receipt.json")) or {}
    final = read_json(str(campaign / "final_receipt.json")) or {}
    report = read_json(str(campaign / "main" / "report.json")) or {}
    progress_record = read_json(str(campaign / "main_progress.json")) or read_json(str(campaign / "main" / "main_progress.json")) or {}
    commit = str(final.get("git_commit") or preflight.get("git_commit") or "")
    status = str(final.get("status") or report.get("status") or training.get("status")
                 or progress_record.get("status") or "PLANNED")
    expected_phases = _optional_int(training.get("expected_training_phases")) or _optional_int(progress_record.get("expected_phases")) or 855
    completed_phases = _optional_int(training.get("completed_training_phases")) or _optional_int(progress_record.get("completed_phases")) or 0
    expected_final = _optional_int(report.get("expected_final_states")) or 765
    completed_final = 0
    expected_cells = _optional_int(report.get("expected_prediction_cells")) or _optional_int(progress_record.get("expected_prediction_cells")) or 900
    completed_cells = 0
    expected_predictions = _optional_int(report.get("expected_scan_predictions")) or _optional_int(progress_record.get("expected_scan_predictions")) or 19548
    failure_ledger = []
    if str(final.get("status", "")).upper() in {"FAILED", "INTERRUPTED"}:
        failure_ledger.append({"kind":"campaign_failure", "stage":final.get("failed_stage"),
                               "exception_type":final.get("exception_type"), "reason":final.get("exception")})

    training_receipts = sorted((campaign / "jobs").rglob("receipt.json")) if (campaign / "jobs").is_dir() else []
    valid_states = set()
    complete_phases = 0
    complete_final_states = 0
    run_ids_by_cell = {}
    for receipt_path in training_receipts:
        receipt = read_json(str(receipt_path))
        if not isinstance(receipt, dict) or receipt.get("schema_version") != "4.0":
            continue
        identity = receipt.get("training_identity") if isinstance(receipt.get("training_identity"), dict) else {}
        job_key = str(receipt.get("job_key") or receipt_path.parent.name)
        phase = str(receipt.get("phase") or identity.get("phase") or "unknown")
        state_path = receipt_path.parent / "final_model.pt"
        state_sha = str(receipt.get("final_state_sha256") or "")
        row_status = str(receipt.get("status") or "UNKNOWN")
        if row_status == "COMPLETE":
            try:
                if not state_path.is_file() or _v4_file_sha256(state_path) != state_sha:
                    raise ValueError("missing final_model.pt or final-state SHA mismatch")
            except Exception as exc:
                row_status = "CORRUPT"
                failure_ledger.append({"kind": "training_state_integrity", "job_key": job_key, "reason": str(exc)})
                counts["artifact_errors"] += 1
            else:
                complete_phases += 1
                if phase != "source_warmup":
                    complete_final_states += 1
                model_sha = str(receipt.get("model_state_sha256") or "")
                if model_sha:
                    valid_states.add(model_sha)
                    model_node = f"v4_model_state:{model_sha}"
                    upsert_node(cur, model_node, "ModelState", f"PECT {identity.get('family_id', '?')} {model_sha[:12]}", {
                        "pipeline_version": "v4", "model_state_sha256": model_sha,
                        "final_state_sha256": state_sha, "family_id": identity.get("family_id"),
                        "cohort_id": _v4_cohort(identity.get("family_id")), "algorithm": receipt.get("algorithm"),
                        "phase": phase, "scope": identity.get("scope"),
                        "training_identity_sha256": receipt.get("training_identity_sha256"),
                    }, source=str(state_path), commit=commit)
                    counts["model_states"] += 1
        run_id = f"v4_run:{campaign_id}:{job_key}"
        run_identity = {
            "pipeline_version": "v4", "campaign_id": campaign_id, "job_key": job_key,
            "phase": phase, "scope": identity.get("scope"), "study_id": identity.get("study_id"),
            "arm_id": identity.get("arm_id"), "source_group_id": identity.get("source_group_id"),
            "family_id": identity.get("family_id"), "cohort_id": _v4_cohort(identity.get("family_id")),
            "algorithm": receipt.get("algorithm") or identity.get("algorithm"),
            "downstream_seed": identity.get("downstream_seed"), "status": row_status,
            "model_state_sha256": receipt.get("model_state_sha256"),
            "source_only_twin_state_sha256": receipt.get("source_only_twin_state_sha256"),
        }
        cur.execute(
            "INSERT INTO pipeline_v4_runs(run_id,campaign_id,job_key,phase,study_id,arm_id,source_group_id,"
            "family_id,cohort_id,algorithm,downstream_seed,status,model_state_sha256,source_only_twin_state_sha256,receipt_path,commit_hash) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(run_id) DO UPDATE SET "
            "status=excluded.status,model_state_sha256=excluded.model_state_sha256,"
            "source_only_twin_state_sha256=excluded.source_only_twin_state_sha256,receipt_path=excluded.receipt_path,commit_hash=excluded.commit_hash",
            (run_id, campaign_id, job_key, phase, identity.get("study_id"), identity.get("arm_id"),
             identity.get("source_group_id"), identity.get("family_id"), _v4_cohort(identity.get("family_id")),
             receipt.get("algorithm") or identity.get("algorithm"), _optional_int(identity.get("downstream_seed")),
             row_status, receipt.get("model_state_sha256"), receipt.get("source_only_twin_state_sha256"),
             str(receipt_path), commit),
        )
        upsert_node(cur, run_id, "Run", f"PECT {phase} {identity.get('arm_id') or identity.get('source_group_id') or ''} {identity.get('family_id', '?')} {receipt.get('algorithm', '?')}",
                    run_identity, source=str(receipt_path), commit=commit)
        counts["runs"] += 1
        if receipt.get("model_state_sha256"):
            add_edge(cur, run_id, f"v4_model_state:{receipt['model_state_sha256']}", "TRAINED_STATE", phase, str(receipt_path), commit=commit)
        twin_sha = receipt.get("source_only_twin_state_sha256")
        if twin_sha:
            add_edge(cur, run_id, f"v4_model_state:{twin_sha}", "PAIRED_WITH_SOURCE_TWIN", "exact committed source-only state", str(receipt_path), commit=commit)
        for field, node_type, prefix in (("study_id", "Study", "study"), ("arm_id", "Arm", "arm"),
                                         ("source_group_id", "SourceGroup", "source_group"),
                                         ("family_id", "ModelFamily", "family"),
                                         ("algorithm", "AdaptationAlgorithm", "algorithm")):
            value = identity.get(field)
            if value:
                node_id = f"v4_{prefix}:{value}"
                upsert_node(cur, node_id, node_type, str(value), {"pipeline_version": "v4", "identity": str(value)}, source=str(receipt_path), commit=commit)
                add_edge(cur, run_id, node_id, "USES", field, str(receipt_path), commit=commit)
        cohort_id = _v4_cohort(identity.get("family_id"))
        if cohort_id != "unknown":
            cohort_node = f"v4_cohort:{cohort_id}"
            upsert_node(cur, cohort_node, "EncoderCohort", cohort_id, {
                "pipeline_version":"v4", "pretrained":cohort_id in {"restricted", "full"},
                "family_id":identity.get("family_id"),
            }, source=str(receipt_path), commit=commit)
            add_edge(cur, run_id, cohort_node, "USES_COHORT", cohort_id, str(receipt_path), commit=commit)

    # Preserve explicit failed jobs in the graph ledger even when no completion receipt exists.
    jobs_root = campaign / "jobs"
    if jobs_root.is_dir():
        for failure_path in sorted(jobs_root.rglob("failure.json")):
            failure = read_json(str(failure_path))
            if not isinstance(failure, dict):
                continue
            job_key = str(failure.get("job_key") or failure_path.parent.name)
            run_id = f"v4_run:{campaign_id}:{job_key}"
            if cur.execute("SELECT 1 FROM pipeline_v4_runs WHERE run_id=?", (run_id,)).fetchone():
                continue
            identity = failure.get("training_identity") if isinstance(failure.get("training_identity"), dict) else {}
            failure_ledger.append({"kind": "training_failure", "job_key": job_key,
                                   "exception_type": failure.get("exception_type"), "reason": failure.get("exception")})
            cur.execute(
                "INSERT INTO pipeline_v4_runs(run_id,campaign_id,job_key,phase,study_id,arm_id,source_group_id,family_id,cohort_id,algorithm,downstream_seed,status,receipt_path,commit_hash) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(run_id) DO UPDATE SET status=excluded.status",
                (run_id,campaign_id,job_key,str(failure.get("phase") or "unknown"),identity.get("study_id"),
                 identity.get("arm_id"),identity.get("source_group_id"),identity.get("family_id"),
                 _v4_cohort(identity.get("family_id")),failure.get("algorithm"),_optional_int(identity.get("downstream_seed")),
                 "FAILED",str(failure_path),commit),
            )
            upsert_node(cur, run_id, "Run", f"PECT FAILED {job_key}", {"pipeline_version":"v4","status":"FAILED",
                        "exception_type":failure.get("exception_type"),"exception":failure.get("exception")},
                        source=str(failure_path),commit=commit)
            counts["runs"] += 1

    # Verify immutable prediction commits before indexing them.
    prediction_lookup = {}
    target_prediction_cell_ids = set()
    target_prediction_count = 0
    predictions_root = campaign / "main"
    if predictions_root.is_dir():
        for manifest_path in sorted(predictions_root.rglob("prediction_manifest.json")):
            manifest = read_json(str(manifest_path))
            if not isinstance(manifest, dict) or manifest.get("schema_version") != "4.0" or manifest.get("scope") != "MAIN":
                continue
            commit_path = manifest_path.parent / "prediction_commit.json"
            try:
                if not commit_path.is_file() or _v4_file_sha256(manifest_path) != (read_json(str(commit_path)) or {}).get("manifest_sha256"):
                    raise ValueError("prediction commit marker missing or manifest SHA mismatch")
                map_path = (manifest_path.parent / str(manifest.get("probability_map_path", ""))).resolve()
                if map_path.parent != manifest_path.parent.resolve() or not map_path.is_file() or _v4_file_sha256(map_path) != manifest.get("probability_map_sha256"):
                    raise ValueError("probability-map missing, unsafe or SHA mismatch")
            except Exception as exc:
                counts["artifact_errors"] += 1
                failure_ledger.append({"kind": "prediction_integrity", "path": str(manifest_path), "reason": str(exc)})
                continue
            identity = {key: manifest.get(key) for key in (
                "study_id", "arm_id", "source_group_id", "family_id", "algorithm", "downstream_seed", "scan_id", "target_role", "scope",
            )}
            prediction_id = _v4_identity_id(f"v4_prediction:{campaign_id}", identity)
            model_sha = str(manifest.get("model_state_sha256") or "")
            twin_sha = str(manifest.get("source_only_twin_state_sha256") or "")
            cohort = _v4_cohort(manifest.get("family_id"))
            cur.execute(
                "INSERT INTO pipeline_v4_predictions(prediction_id,campaign_id,study_id,arm_id,source_group_id,family_id,cohort_id,algorithm,downstream_seed,scan_id,target_role,model_state_sha256,source_only_twin_state_sha256,manifest_path,manifest_sha256,probability_map_sha256,status,commit_hash) "
                "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(prediction_id) DO UPDATE SET manifest_path=excluded.manifest_path,manifest_sha256=excluded.manifest_sha256,probability_map_sha256=excluded.probability_map_sha256,status=excluded.status,commit_hash=excluded.commit_hash",
                (prediction_id,campaign_id,manifest.get("study_id"),manifest.get("arm_id"),manifest.get("source_group_id"),
                 manifest.get("family_id"),cohort,manifest.get("algorithm"),_optional_int(manifest.get("downstream_seed")),
                 str(manifest.get("scan_id")),manifest.get("target_role"),model_sha,twin_sha,str(manifest_path),
                 _v4_file_sha256(manifest_path),manifest.get("probability_map_sha256"),"COMMITTED",commit),
            )
            upsert_node(cur,prediction_id,"Prediction",f"PECT {manifest.get('arm_id')} {manifest.get('family_id')} {manifest.get('algorithm')} {manifest.get('scan_id')}",
                        {"pipeline_version":"v4",**identity,"cohort_id":cohort,"model_state_sha256":model_sha,
                         "source_only_twin_state_sha256":twin_sha,"probability_map_sha256":manifest.get("probability_map_sha256"),
                         "target_labels_opened":manifest.get("target_labels_opened")},source=str(manifest_path),commit=commit)
            model_node = f"v4_model_state:{model_sha}" if model_sha else ""
            if model_node and cur.execute("SELECT 1 FROM nodes WHERE id=?", (model_node,)).fetchone():
                add_edge(cur,prediction_id,model_node,"PREDICTED_WITH","committed native model state",str(manifest_path),commit=commit)
            if twin_sha and cur.execute("SELECT 1 FROM nodes WHERE id=?", (f"v4_model_state:{twin_sha}",)).fetchone():
                add_edge(cur,prediction_id,f"v4_model_state:{twin_sha}","PAIRED_TO_SOURCE_TWIN","exact source-only model state",str(manifest_path),commit=commit)
            for field, node_type, prefix in (("study_id","Study","study"),("arm_id","Arm","arm"),
                                             ("source_group_id","SourceGroup","source_group"),
                                             ("family_id","ModelFamily","family"),("algorithm","AdaptationAlgorithm","algorithm")):
                value = manifest.get(field)
                if value:
                    node_id=f"v4_{prefix}:{value}"
                    upsert_node(cur,node_id,node_type,str(value),{"pipeline_version":"v4","identity":str(value)},source=str(manifest_path),commit=commit)
                    add_edge(cur,prediction_id,node_id,"USES",field,str(manifest_path),commit=commit)
            if cohort != "unknown":
                cohort_node = f"v4_cohort:{cohort}"
                upsert_node(cur,cohort_node,"EncoderCohort",cohort,{"pipeline_version":"v4","family_id":manifest.get("family_id")},source=str(manifest_path),commit=commit)
                add_edge(cur,prediction_id,cohort_node,"USES_COHORT",cohort,str(manifest_path),commit=commit)
            prediction_lookup[(str(manifest.get("study_id")),str(manifest.get("arm_id")),str(manifest.get("family_id")),
                               str(manifest.get("algorithm")),str(manifest.get("downstream_seed")),str(manifest.get("scan_id")))] = prediction_id
            if manifest.get("target_role") in {"target_eval", "target_query"}:
                target_prediction_count += 1
                target_prediction_cell_ids.add((str(manifest.get("arm_id")),str(manifest.get("family_id")),
                    str(manifest.get("algorithm")),str(manifest.get("downstream_seed")),str(manifest.get("scan_id")),
                    str(manifest.get("cell_identity_sha256"))))
            if manifest.get("target_role") == "source_calibration":
                prediction_lookup[("SOURCE_RETENTION",str(manifest.get("source_group_id")),str(manifest.get("family_id")),
                                   str(manifest.get("algorithm")),str(manifest.get("downstream_seed")),str(manifest.get("scan_id")))] = prediction_id
            counts["predictions"] += 1

    cell_root = campaign / "main" / "predictions"
    if cell_root.is_dir():
        for cell_receipt_path in sorted(cell_root.rglob("cell_receipt.json")):
            cell_receipt = read_json(str(cell_receipt_path))
            if not isinstance(cell_receipt, dict) or cell_receipt.get("schema_version") != "4.0":
                continue
            cell_identity = cell_receipt.get("identity") if isinstance(cell_receipt.get("identity"), dict) else {}
            expected_scan_ids = sorted(map(str, cell_receipt.get("expected_scan_ids", [])))
            completed_scan_ids = sorted(map(str, cell_receipt.get("completed_scan_ids", [])))
            cell_key = (str(cell_identity.get("arm_id")),str(cell_identity.get("family_id")),
                        str(cell_identity.get("algorithm")),str(cell_identity.get("downstream_seed")))
            valid_cell = (cell_receipt.get("status") == "COMPLETE" and expected_scan_ids
                          and expected_scan_ids == completed_scan_ids
                          and _optional_int(cell_receipt.get("complete_scan_count")) == len(expected_scan_ids)
                          and _optional_int(cell_receipt.get("expected_scan_count")) == len(expected_scan_ids))
            if valid_cell:
                valid_cell = all((cell_key[0],cell_key[1],cell_key[2],cell_key[3],scan_id,
                                  str(cell_receipt.get("identity_sha256"))) in target_prediction_cell_ids
                                 for scan_id in expected_scan_ids)
            if valid_cell:
                completed_cells += 1
            else:
                counts["artifact_errors"] += 1
                failure_ledger.append({"kind":"prediction_cell_integrity","path":str(cell_receipt_path),
                                       "reason":"receipt/status/coverage does not match committed target prediction manifests"})

    bundle_root = campaign / "main" / "bundles"
    if bundle_root.is_dir():
        for bundle_manifest_path in sorted(bundle_root.rglob("manifest.json")):
            bundle_manifest = read_json(str(bundle_manifest_path))
            if not isinstance(bundle_manifest, dict) or bundle_manifest.get("schema_version") != "4.0" or bundle_manifest.get("bundle_kind") != "v4_native_head_v1":
                continue
            bundle_sha = _v4_file_sha256(bundle_manifest_path)
            bundle_id = f"v4_bundle:{campaign_id}:{bundle_sha}"
            model_sha = str(bundle_manifest.get("model_state_sha256") or "")
            bundle_attrs = {
                "pipeline_version":"v4", "family_id":bundle_manifest.get("family_id"),
                "cohort_id":_v4_cohort(bundle_manifest.get("family_id")), "algorithm":bundle_manifest.get("algorithm"),
                "model_state_sha256":model_sha, "manifest_sha256":bundle_sha,
                "source_group_id":bundle_manifest.get("provenance",{}).get("source_group_id"),
                "arm_id":bundle_manifest.get("provenance",{}).get("arm_id"),
                "training_identity_sha256":bundle_manifest.get("provenance",{}).get("training_identity_sha256"),
            }
            upsert_node(cur,bundle_id,"ModelBundle",f"PECT bundle {bundle_manifest.get('family_id')} {bundle_manifest.get('algorithm')}",
                        bundle_attrs,source=str(bundle_manifest_path),commit=commit)
            add_edge(cur,f"v4_campaign:{campaign_id}",bundle_id,"EXPORTED_BUNDLE","PECT portable inference bundle",str(bundle_manifest_path),commit=commit)
            if model_sha and cur.execute("SELECT 1 FROM nodes WHERE id=?", (f"v4_model_state:{model_sha}",)).fetchone():
                add_edge(cur,bundle_id,f"v4_model_state:{model_sha}","PACKAGES_STATE","exact model tensor state",str(bundle_manifest_path),commit=commit)
            counts["bundles"] += 1

    def ingest_metric_csv(filename, metric_scope):
        nonlocal counts
        path = campaign / "main" / "reports" / filename
        if not path.is_file():
            return
        cur_artifact = f"v4_artifact:{campaign_id}:{filename}"
        upsert_node(cur, cur_artifact, "Artifact", f"PECT {campaign_id}/{filename}",
                    {"pipeline_version":"v4","kind":metric_scope,"sha256":_v4_file_sha256(path)},source=str(path),commit=commit)
        campaign_node = f"v4_campaign:{campaign_id}"
        add_edge(cur,campaign_node,cur_artifact,"HAS_ARTIFACT",metric_scope,str(path),commit=commit)
        with path.open("r",encoding="utf-8-sig",newline="") as stream:
            for row in csv.DictReader(stream):
                metric = str(row.get("metric") or "")
                dimensions = {key: row.get(key) for key in (
                    "study_id","arm_id","source_group_id","family_id","algorithm","downstream_seed","scan_id","split","panel",
                )}
                dimensions["cohort_id"] = _v4_cohort(dimensions.get("family_id"))
                prediction_id = prediction_lookup.get((str(dimensions.get("study_id")),str(dimensions.get("arm_id")),
                    str(dimensions.get("family_id")),str(dimensions.get("algorithm")),str(dimensions.get("downstream_seed")),str(dimensions.get("scan_id"))))
                if prediction_id is None and metric_scope == "source_retention":
                    prediction_id = prediction_lookup.get(("SOURCE_RETENTION",str(dimensions.get("source_group_id")),
                        str(dimensions.get("family_id")),str(dimensions.get("algorithm")),str(dimensions.get("downstream_seed")),str(dimensions.get("scan_id"))))
                values = []
                excluded = {"study_id","arm_id","axis","source_group_id","family_id","algorithm","downstream_seed","scan_id",
                            "panel","score_id","metric","aggregation","scan_count","direction_count","count","split"}
                for key, raw in row.items():
                    if key in excluded or raw in (None, ""):
                        continue
                    number = _v4_float(raw)
                    if number is None:
                        continue
                    if metric_scope in {"aggregate", "paired_delta"}:
                        name = f"{metric}.{key}" if metric else key
                    else:
                        name = key
                    values.append((name, number, key))
                if metric_scope == "paired_delta" and metric:
                    values = [(f"delta.{metric}", _v4_float(row.get("signed_gain_positive_is_better")), "signed_gain_positive_is_better")]
                    values = [(name, number, field) for name, number, field in values if number is not None]
                for metric_name, number, value_field in values:
                    extra = {"aggregation":row.get("aggregation"),"source_row_metric":metric,
                             "twin_value":_v4_float(row.get("twin_value")),"adapted_value":_v4_float(row.get("adapted_value")),
                             "value_field":value_field}
                    _v4_upsert_metric(cur,campaign_id=campaign_id,metric_scope=metric_scope,metric_name=metric_name,
                        value=number,source_file=str(path),commit_hash=commit,prediction_id=prediction_id,
                        dimensions=dimensions,extra=extra)
                    counts["metrics"] += 1

    ingest_metric_csv("scan_metrics.csv", "scan")
    ingest_metric_csv("aggregate_metrics.csv", "aggregate")
    ingest_metric_csv("paired_scan_deltas.csv", "paired_delta")
    ingest_metric_csv("source_retention.csv", "source_retention")

    missing_phases = max(0, int(expected_phases) - int(complete_phases))
    missing_final_states = max(0, int(expected_final) - int(complete_final_states))
    missing_predictions = max(0, int(expected_predictions) - int(target_prediction_count))
    missing_cells = max(0, int(expected_cells) - int(completed_cells))
    if counts["artifact_errors"]:
        ledger_status = "ARTIFACT_ERRORS"
    elif status == "COMPLETE" and (missing_phases or missing_final_states or missing_predictions or missing_cells):
        ledger_status = "INCOMPLETE_LEDGER"
    else:
        ledger_status = status
    campaign_identity = {
        "pipeline_version":"v4","profile":"reuse_frozen_jepa_v4","status":ledger_status,
        "requested_config_fingerprint":training.get("requested_config_fingerprint") or final.get("requested_config_fingerprint") or preflight.get("requested_config_fingerprint"),
        "source_identity":training.get("source_identity") or final.get("source_identity") or preflight.get("source_identity"),
        "git_commit":commit,"pin_lock_fingerprint":final.get("pin_lock_fingerprint") or preflight.get("pin_lock_fingerprint"),
        "expected_training_phases":expected_phases,"completed_training_phases":complete_phases,
        "missing_training_phases":missing_phases,"expected_final_states":expected_final,"completed_final_states":complete_final_states,
        "missing_final_states":missing_final_states,
        "expected_prediction_cells":expected_cells,"completed_prediction_cells":completed_cells,
        "missing_prediction_cells":missing_cells,
        "expected_scan_predictions":expected_predictions,"completed_scan_predictions":target_prediction_count,
        "missing_scan_predictions":missing_predictions,"failure_ledger":failure_ledger,
    }
    cur.execute(
        "INSERT INTO pipeline_v4_campaigns(campaign_id,status,requested_config_fingerprint,source_identity,git_commit,"
        "expected_training_phases,completed_training_phases,expected_final_states,completed_final_states,expected_prediction_cells,"
        "completed_prediction_cells,expected_scan_predictions,completed_scan_predictions,source_path,updated_at) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(campaign_id) DO UPDATE SET status=excluded.status,"
        "requested_config_fingerprint=excluded.requested_config_fingerprint,source_identity=excluded.source_identity,"
        "git_commit=excluded.git_commit,expected_training_phases=excluded.expected_training_phases,"
        "completed_training_phases=excluded.completed_training_phases,expected_final_states=excluded.expected_final_states,"
        "completed_final_states=excluded.completed_final_states,expected_prediction_cells=excluded.expected_prediction_cells,"
        "completed_prediction_cells=excluded.completed_prediction_cells,expected_scan_predictions=excluded.expected_scan_predictions,"
        "completed_scan_predictions=excluded.completed_scan_predictions,source_path=excluded.source_path,updated_at=excluded.updated_at",
        (campaign_id,ledger_status,campaign_identity["requested_config_fingerprint"],campaign_identity["source_identity"],commit,
         expected_phases,complete_phases,expected_final,complete_final_states,expected_cells,completed_cells,
         expected_predictions,target_prediction_count,str(campaign),time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())),
    )
    campaign_node=f"v4_campaign:{campaign_id}"
    upsert_node(cur,campaign_node,"Campaign",f"PECT frozen JEPA reuse {campaign_id}",campaign_identity,source=str(campaign),commit=commit)
    counts["campaigns"] = 1
    return counts


def update_knowledge_graph(
    root,
    db_path=None,
    **kwargs,
):
    """Authoritative API entrypoint called by Worker Stage S15_KNOWLEDGE_UPDATE.
    
    Safe, non-destructive synchronization of pipeline results into SQLite.
    """
    root_path = Path(root).resolve()
    target_db = Path(db_path).resolve() if db_path else Path(resolve_repo_path(os.path.join("knowledge", "graph.sqlite"), must_exist=False))
    target_db.parent.mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(str(target_db))
    cur = con.cursor()

    try:
        cur.executescript(DDL)
        cur.executescript(PIPELINE_V3_DDL)
        cur.executescript(PIPELINE_V4_DDL)

        # 2. Record Pre-Ingest Legacy Node Count (Legacy Preservation Invariant)
        pre_legacy_count = cur.execute("SELECT COUNT(*) FROM nodes WHERE id LIKE 'exp%'").fetchone()[0]

        # 3. Perform Pipeline V3 Ingestion
        counts = ingest_pipeline_v3_campaign(cur=cur, campaign_dir=root_path)
        v4_counts = ingest_pipeline_v4_campaign(cur=cur, campaign_dir=root_path)

        # 4. Check the invariant before commit so rollback undoes every ingestion write.
        post_legacy_count = cur.execute("SELECT COUNT(*) FROM nodes WHERE id LIKE 'exp%'").fetchone()[0]
        if post_legacy_count < pre_legacy_count:
            raise RuntimeError(
                f"Legacy Preservation Invariant Violation: Legacy node count dropped from {pre_legacy_count} to {post_legacy_count}!"
            )
        con.commit()
    except Exception:
        con.rollback()
        con.close()
        raise

    con.close()
    return {
        "status": "complete",
        "stage": "S15_KNOWLEDGE_UPDATE",
        "db": str(target_db),
        "root": str(root_path),
        "ingested_counts": {"pipeline_v3": counts, "pipeline_v4": v4_counts},
        "legacy_nodes_preserved": post_legacy_count,
    }


def build(runs_dir, db_path, seed_path, extra_dirs=None, v3_runs=None, v4_runs=None):
    runs_dir = resolve_repo_path(runs_dir, must_exist=False)
    db_path = resolve_repo_path(db_path, must_exist=False)
    seed_path = resolve_repo_path(seed_path, must_exist=False)
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    con = sqlite3.connect(db_path)
    cur = con.cursor()
    cur.executescript(DDL)
    cur.executescript(PIPELINE_V3_DDL)
    cur.executescript(PIPELINE_V4_DDL)
    if v4_runs is None:
        v4_runs = os.path.join("experiments", "pect_pipeline")

    seed = read_json(seed_path) or {}
    for h in seed.get("hypotheses", []):
        upsert_node(cur, h["id"], "Hypothesis", h["label"],
                    {"status": h.get("status", "?")}, source="seed_causal.json")
    for fm in seed.get("failures", []):
        upsert_node(cur, fm["id"], "FailureMechanism", fm["label"], source="seed_causal.json")
    for inv in seed.get("invariants", []):
        upsert_node(cur, inv["id"], "Invariant", inv["label"],
                    source="seed_causal.json:invariants")
    for r in seed.get("readouts", []):
        upsert_node(cur, r["id"], "Readout", r["label"],
                    {"status": r.get("status", "?")}, source="seed_causal.json")
    for c in seed.get("components", []):
        upsert_node(cur, c["id"], "Component", c["label"], source="seed_causal.json")

    run_dirs = []
    if os.path.isdir(runs_dir):
        run_dirs = [(d, os.path.join(runs_dir, d)) for d in sorted(os.listdir(runs_dir))
                    if os.path.isdir(os.path.join(runs_dir, d))]

    # Discovery of WO benchmark directories
    IGNORED_SUBDIRS = {"readouts", "feature_cache", "__pycache__", "cache", "plots"}
    if extra_dirs:
        seen_dirs = set()
        for ed in extra_dirs:
            if not os.path.isabs(ed):
                cand = os.path.join(ROOT_DIR, ed)
                if os.path.isdir(cand):
                    ed = cand
            if not os.path.isdir(ed):
                continue
            norm_ed = os.path.normpath(os.path.abspath(ed))
            if norm_ed in seen_dirs:
                continue
            seen_dirs.add(norm_ed)
            wo_prefix = os.path.basename(norm_ed)

            has_summary = (os.path.exists(os.path.join(ed, "master_benchmark_summary.json"))
                           or os.path.exists(os.path.join(ed, "master_benchmark_metrics.csv"))
                           or os.path.exists(os.path.join(ed, "audit_results.json")))
            if has_summary:
                run_dirs.append((wo_prefix, ed))
                continue

            for d in sorted(os.listdir(ed)):
                if d in IGNORED_SUBDIRS:
                    continue
                sub = os.path.join(ed, d)
                if os.path.isdir(sub):
                    sub_norm = os.path.normpath(os.path.abspath(sub))
                    if sub_norm not in seen_dirs:
                        seen_dirs.add(sub_norm)
                        run_dirs.append((f"{wo_prefix}:{d}", sub))

    n_metrics = 0
    report = []
    for run, rdir in progress(run_dirs,desc="Rebuild research graph",unit="run"):
        cfg = (read_json(os.path.join(rdir, "config.json"))
               or read_json(os.path.join(rdir, "config_resume.json"))
               or read_json(os.path.join(rdir, "protocol_manifest.json"))
               or {})
        git = read_json(os.path.join(rdir, "git_info.json")) or {}
        commit = git.get("commit", "")
        ov = (seed.get("run_overrides") or {}).get(run, {})
        has_eval = (os.path.exists(os.path.join(rdir, "evaluation_results", "master_benchmark_summary.json"))
                    or os.path.exists(os.path.join(rdir, "master_benchmark_summary.json")))
        status = ov.get("status", "EVALUATED" if has_eval else "NO_EVAL_YET")
        attrs = {"status": status, "telemetry": ov.get("telemetry", "?"),
                 "verdict": ov.get("verdict", ""),
                 "tokenizer_type": cfg.get("tokenizer_type", "?"),
                 "inv_weight": cfg.get("inv_weight", "?"),
                 "inv_cosine": cfg.get("inv_cosine", "?"),
                 "inv_predictor": cfg.get("inv_predictor", "?"),
                 "inv_oracle_mask": cfg.get("inv_oracle_mask", "?"),
                 "inv_start_epoch": cfg.get("inv_start_epoch", "?"),
                 "xcov_weight": cfg.get("xcov_weight", "?"),
                 "config": cfg}
        attrs.update(parse_training_metrics(rdir))
        upsert_node(cur, run, "Run", cfg.get("exp_name", run), attrs,
                    source=os.path.join(rdir, "config.json"), commit=commit)
        cfg_node = f"artifact:{run}:config.json"
        upsert_node(cur, cfg_node, "Artifact", f"{run}/config.json",
                    {"kind": "config"}, source=os.path.join(rdir, "config.json"), commit=commit)
        add_edge(cur, run, cfg_node, "MEASURED_ON", "config snapshot", cfg_node, commit=commit)

        for tok in ("tokenizer_type",):
            if cfg.get(tok):
                cid = f"component:tokenizer={cfg[tok]}"
                upsert_node(cur, cid, "Component", f"{tok}={cfg[tok]}",
                            {"from_config": True}, source=os.path.join(rdir, "config.json"))
                add_edge(cur, run, cid, "CONFIGURED_WITH", f"{tok}={cfg[tok]}",
                         os.path.join(rdir, "config.json"))

        suite_recs = parse_suite_metrics(rdir)
        ro_recs, ro_ver, ro_path = parse_readout_metrics(rdir)
        audit_recs = parse_audit_metrics(rdir)

        for suffix, name, value, split, slc, ro in suite_recs + ro_recs:
            mid = f"metric:{run}:{suffix}"
            if suffix.startswith("proto:"):
                art = ("master_benchmark_summary.json"
                       if os.path.exists(os.path.join(rdir, "master_benchmark_summary.json"))
                       else "evaluation_results/master_benchmark_summary.json")
            elif suffix.startswith("suite:") and ":sensor:" not in suffix:
                art = "evaluation_results/master_benchmark_summary.json"
            elif ":sensor:" in suffix and ro == "suite":
                art = "evaluation_results/master_benchmark_metrics.csv"
            else:
                art = ro_path or "readout_diagnostics.csv"
            aid = f"artifact:{run}:{os.path.basename(art)}"
            upsert_node(cur, aid, "Artifact", f"{run}/{os.path.basename(art)}",
                        {"kind": "eval"}, source=os.path.join(rdir, art), commit=commit)
            upsert_node(cur, mid, "Metric", f"{run} {split}/{slc} {name}={value:.4f}",
                        {"value": value, "metric": name, "split": split,
                         "slice": slc, "readout": ro}, source=os.path.join(rdir, art),
                        commit=commit)
            add_edge(cur, mid, aid, "MEASURED_ON", "parsed value", art, commit=commit)
            add_edge(cur, run, mid, "EVALUATED_WITH", "evaluation metric", art, commit=commit)
            n_metrics += 1

        for suffix, name, value, split, slc, ro, audit_path in audit_recs:
            mid = f"metric:{run}:{suffix}"
            aid = f"artifact:{run}:{os.path.basename(audit_path)}"
            upsert_node(cur, aid, "Artifact", f"{run}/{os.path.basename(audit_path)}",
                        {"kind": "audit"}, source=audit_path, commit=commit)
            upsert_node(cur, mid, "Metric", f"{run} {split}/{slc} {name}={value:.4f}",
                        {"value": value, "metric": name, "split": split,
                         "slice": slc, "readout": ro}, source=audit_path, commit=commit)
            add_edge(cur, mid, aid, "MEASURED_ON", "parsed audit metric", audit_path, commit=commit)
            add_edge(cur, run, mid, "EVALUATED_WITH", "audit metric", audit_path, commit=commit)
            n_metrics += 1

        wo_scan_recs = parse_wo_benchmark_metrics(rdir, run)
        for suffix, name, value, split, slc, ro, csv_p, extra_attrs in wo_scan_recs:
            mid = f"metric:{run}:{suffix}"
            aid = f"artifact:{run}:{os.path.basename(csv_p)}"
            upsert_node(cur, aid, "Artifact", f"{run}/{os.path.basename(csv_p)}",
                        {"kind": "per_scan_metrics"}, source=csv_p, commit=commit)
            m_attrs = {
                "value": value, "metric": name, "split": split, "slice": slc, "readout": ro,
                **extra_attrs
            }
            upsert_node(cur, mid, "Metric", f"{run} {extra_attrs.get('file','')} {name}={value:.4f}",
                        m_attrs, source=csv_p, commit=commit)
            add_edge(cur, mid, aid, "MEASURED_ON", "per-scan metric from csv", csv_p, commit=commit)
            add_edge(cur, run, mid, "EVALUATED_WITH", "per-scan metric", csv_p, commit=commit)
            n_metrics += 1

        if ro_ver:
            add_edge(cur, run, "R-P0", "EVALUATED_WITH", f"readout matrix {ro_ver}",
                     ro_path or "")

        t = next((v for sfx, n, v, sp, sl, ro in suite_recs
                  if sfx in ("suite:test:linear_probe_auc_mean", "proto:exp71a_concat:linear_probe:test:auc_mean",
                             "proto:jepa_pretrained_128:test:whitened_lr_auc_mean",
                             "proto:jepa_pretrained_128:test:raw_lr_auc_mean")), None)
        p1u = next((v for sfx, n, v, sp, sl, ro in ro_recs
                    if n == "auc_p1u_s2" and sp == "test" and sl == "all"), None)
        report.append((run, status, t, p1u, ro_ver))

    n_metrics += ingest_campaigns(cur)
    if v3_runs:
        v3_p = Path(resolve_repo_path(v3_runs, must_exist=False))
        if v3_p.is_dir():
            if (v3_p / "effective_plan.json").exists() or (v3_p / "jobs").exists() or (v3_p / "plan.json").exists():
                v3_cnt = ingest_pipeline_v3_campaign(cur, v3_p)
                n_metrics += v3_cnt.get("metrics", 0)
            else:
                for sub in sorted(v3_p.iterdir()):
                    if sub.is_dir() and not sub.name.startswith("_") and "smoke" not in sub.name.lower():
                        v3_cnt = ingest_pipeline_v3_campaign(cur, sub)
                        n_metrics += v3_cnt.get("metrics", 0)

    if v4_runs:
        v4_path = Path(resolve_repo_path(v4_runs, must_exist=False))
        candidates = [v4_path] if _looks_like_v4_campaign(v4_path) else (
            [path for path in sorted(v4_path.iterdir()) if path.is_dir() and _looks_like_v4_campaign(path)]
            if v4_path.is_dir() else []
        )
        v4_totals = {"campaigns": 0, "runs": 0, "model_states": 0, "predictions": 0, "bundles": 0, "metrics": 0,
                     "artifact_errors": 0}
        for candidate in candidates:
            result = ingest_pipeline_v4_campaign(cur, candidate)
            for key in v4_totals:
                v4_totals[key] += int(result.get(key, 0))
        n_metrics += v4_totals["metrics"]
        print(f"pipeline_v4={json.dumps(v4_totals, sort_keys=True)}")

    for e in seed.get("edges", []):
        add_edge(cur, e["src"], e["dst"], e["rel"], e.get("rationale", ""),
                 e.get("source", ""), commit="")
    con.commit()

    print(f"runs={len(run_dirs)} metrics={n_metrics} "
          f"nodes={cur.execute('SELECT COUNT(*) FROM nodes').fetchone()[0]} "
          f"edges={cur.execute('SELECT COUNT(*) FROM edges').fetchone()[0]}")
    print(f"{'run':45s} {'status':24s} {'testLP':>7s} {'testP1u_s2':>10s} readout")
    for run, status, t, p1u, rover in report:
        ts = f"{t:.4f}" if t is not None else "    n/a"
        ps = f"{p1u:.4f}" if p1u is not None else "      n/a"
        print(f"{run:45s} {status:24s} {ts:>7s} {ps:>10s} {rover or '-'}")
    con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=os.path.join("experiments", "cross_condition", "runs"))
    ap.add_argument("--db", default=os.path.join("src",
                                                 "knowledge", "graph.sqlite"))
    ap.add_argument("--seed", default=os.path.join("src",
                                                   "knowledge", "seed_causal.json"))
    ap.add_argument("--v3-runs", "--v3_runs", "--pipeline-root", default=None,
                    help="Path to pipeline V3 campaign root or execution directory")
    ap.add_argument("--v4-runs", default=os.path.join("experiments", "pect_pipeline"),
                    help="Path to a V4 reuse campaign root or a directory containing V4 campaign roots")
    ap.add_argument("--extra-dirs", nargs="*", default=[
        os.path.join("src", "experiments", "wo_20261028_registration"),
        os.path.join("src", "experiments", "wo_20261027_r3"),
        os.path.join("src", "experiments", "wo_20261027_r2"),
        os.path.join("src", "experiments", "wo_20261027"),
    ])
    a = ap.parse_args()
    build(a.runs_dir, a.db, a.seed, extra_dirs=a.extra_dirs, v3_runs=a.v3_runs, v4_runs=a.v4_runs)

