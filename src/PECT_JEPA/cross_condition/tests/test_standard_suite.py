"""Deterministic unit tests for the standardized 5-task PECT evaluation suite."""
from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from src.PECT_JEPA.cross_condition.evaluation.standard_suite import (
    _otsu_threshold_1d,
    compute_detrend_l2_score_maps,
    eval_multitask_sizing,
    eval_rivet_clutter_rejection,
    eval_unsupervised_mahalanobis_task,
    extract_multiring_descriptor,
    extract_unthresholded_candidates,
    measure_psf_fwhm,
    parse_corrosion_multitask_objects,
    parse_rivet_v2_clutter_objects,
    run_standard_5task_suite,
)
from src.PECT_JEPA.cross_condition.evaluation.metrics import GroundTruthObject, ObjectCandidate


REPO_ROOT = Path(__file__).resolve().parents[4]


def _make_synthetic_dataset(seed: int = 42):
    rng = np.random.RandomState(seed)
    corr_cfg = json.loads((REPO_ROOT / "data/ground_truth/corrosion/corrosion_flaws_config.json").read_text("utf-8"))
    r2_cfg = json.loads((REPO_ROOT / "data/ground_truth/rivet_v2/rivet_v2_flaws_config.json").read_text("utf-8"))
    corr_mask = np.load(REPO_ROOT / "data/ground_truth/corrosion/corrosion_gt_mask.npy")
    r2_mask = np.load(REPO_ROOT / "data/ground_truth/rivet_v2/rivet_v2_gt_mask.npy")

    gt_masks = {"Corrosion": corr_mask, "Rivet_v2": r2_mask}
    cad_configs = {"Corrosion": corr_cfg, "Rivet_v2": r2_cfg}

    corr_objs = parse_corrosion_multitask_objects(corr_cfg)
    corroded_r2, _ = parse_rivet_v2_clutter_objects(r2_cfg)

    rr, cc = np.mgrid[0:270, 0:270]
    feature_maps = {}
    meta_by_scan = {}

    specs = [
        ("c_tr_1", "Hall_Pot_Core", "Square", "z1", "Corrosion"),
        ("c_tr_2", "Hall_Air_Core", "Gaussian", "z3", "Corrosion"),
        ("c_va_1", "Hall_Pot_Core", "Gaussian", "z1", "Corrosion"),
        ("c_te_1", "TMR", "Chirp", "z2", "Corrosion"),
        ("r_tr_1", "Hall_Pot_Core", "Square", "z1", "Rivet_v2"),
        ("r_va_1", "Hall_Air_Core", "Gaussian", "z1", "Rivet_v2"),
        ("r_te_1", "TMR", "Chirp", "z2", "Rivet_v2"),
    ]
    D = 12
    for sid, sen, wav, z, sp in specs:
        z_map = rng.normal(0.0, 0.15, size=(270, 270, D)).astype(np.float32)
        # Condition offset along last 2 dims (orthogonal to flaw channels 0..3)
        z_map[..., -2] += 1.0 if sen == "TMR" else -0.5
        z_map[..., -1] += 1.0 if wav == "Chirp" else 0.0

        if sp == "Corrosion":
            sigma = 3.0 if z == "z1" else (4.5 if z == "z2" else 6.0)
            for obj in corr_objs:
                d2 = (rr - obj["y"]) ** 2 + (cc - obj["x"]) ** 2
                bump = np.exp(-d2 / (2.0 * (sigma ** 2)))
                z_map[..., 0] += (1.2 * obj["diameter_mm"] / 10.0) * bump
                z_map[..., 1] += (1.0 * obj["depth_mm"]) * bump
                z_map[..., 2] += (0.5 * np.log1p(obj["volume_mm3"])) * bump
        else:
            for obj in corroded_r2:
                d2 = (rr - obj["y"]) ** 2 + (cc - obj["x"]) ** 2
                bump = np.exp(-d2 / (2.0 * (3.5 ** 2)))
                z_map[..., 0] += 1.5 * bump
                z_map[..., 1] += 1.2 * bump

        feature_maps[sid] = z_map
        meta_by_scan[sid] = {"sensor": sen, "waveform": wav, "liftoff": z, "specimen": sp}

    return feature_maps, meta_by_scan, gt_masks, cad_configs


class TestStandardSuite(unittest.TestCase):
    def test_rivet_v2_config_split(self):
        r2_cfg = json.loads((REPO_ROOT / "data/ground_truth/rivet_v2/rivet_v2_flaws_config.json").read_text("utf-8"))
        corroded, sound = parse_rivet_v2_clutter_objects(r2_cfg)
        self.assertEqual(len(corroded), 25)
        self.assertEqual(len(sound), 6)

    def test_multiring_descriptor_independent_of_true_diameter(self):
        fmap = np.arange(270 * 270 * 4, dtype=np.float32).reshape(270, 270, 4)
        d1 = extract_multiring_descriptor(fmap, 100.0, 100.0)
        d2 = extract_multiring_descriptor(fmap, 100.0, 100.0, bg_signature=np.array([1.0, 2.0]))
        self.assertEqual(d1.shape, (16,))
        self.assertEqual(d2.shape, (18,))
        self.assertTrue(np.allclose(d1, d2[:16]))

    def test_unsupervised_maha_zero_gt_leakage(self):
        fmaps, metas, gts, cads = _make_synthetic_dataset(seed=7)
        res1 = eval_unsupervised_mahalanobis_task(fmaps, metas, gts, cads, ["c_te_1"])
        # Corrupt GT mask of test scan in a copy: Mahalanobis score map must be invariant!
        bad_gts = dict(gts)
        bad_gts["Corrosion"] = np.zeros_like(gts["Corrosion"])
        bad_gts["Corrosion"][0:20, 0:20] = 1
        res2 = eval_unsupervised_mahalanobis_task(fmaps, metas, bad_gts, cads, ["c_te_1"])
        self.assertTrue(np.allclose(res1["score_maps"]["c_te_1"], res2["score_maps"]["c_te_1"]))

    def test_end_to_end_sizing_missed_object_denominator(self):
        fmaps, metas, _, cads = _make_synthetic_dataset(seed=11)
        # Provide only 5 candidates out of 25 flaws -> detection_rate must be <= 0.20 and e2e <= 0.20
        objs = parse_corrosion_multitask_objects(cads["Corrosion"])
        cands = {
            "c_te_1": [ObjectCandidate(x=o["x"], y=o["y"], score=0.95, scan_id="c_te_1") for o in objs[:5]]
        }
        res = eval_multitask_sizing(
            fmaps, metas, cads["Corrosion"],
            train_ids=["c_tr_1", "c_tr_2"], test_ids=["c_te_1"],
            candidates_by_scan=cands, operating_threshold=0.5,
        )
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(res["end_to_end"]["n_total_gt"], 25)
        self.assertEqual(res["end_to_end"]["n_detected"], 5)
        self.assertAlmostEqual(res["end_to_end"]["detection_rate"], 0.2, places=4)
        self.assertLessEqual(res["end_to_end"]["end_to_end_success_rates_mm"][2.0], 0.2)
        self.assertGreater(res["known_location"]["diameter_mm"]["spearman_r"], 0.8)

    def test_psf_fwhm_and_determinism(self):
        fmaps, metas, gts, cads = _make_synthetic_dataset(seed=21)
        out1 = run_standard_5task_suite(
            fmaps, metas, gts, cads,
            train_ids=["c_tr_1", "c_tr_2", "r_tr_1"],
            val_ids=["c_va_1", "r_va_1"],
            test_ids=["c_te_1", "r_te_1"],
            seed=42, run_few_shot=True,
        )
        out2 = run_standard_5task_suite(
            fmaps, metas, gts, cads,
            train_ids=["c_tr_1", "c_tr_2", "r_tr_1"],
            val_ids=["c_va_1", "r_va_1"],
            test_ids=["c_te_1", "r_te_1"],
            seed=42, run_few_shot=True,
        )
        self.assertEqual(json.dumps(out1, sort_keys=True), json.dumps(out2, sort_keys=True))
        self.assertGreater(out1["task2_unsupervised_mahalanobis"]["object_ap"], 0.8)
        self.assertGreater(out1["task4_rivet_clutter_rejection"]["mahalanobis"]["rivet_auroc_mean"], 0.9)

        # Check PSF FWHM ordering: wider Gaussian gives larger FWHM radius
        rr, cc = np.mgrid[0:60, 0:60]
        gt_one = [GroundTruthObject(id="1", x=30.0, y=30.0)]
        r_narrow = measure_psf_fwhm(np.exp(-((rr - 30) ** 2 + (cc - 30) ** 2) / (2 * 2.0 ** 2)), gt_one)
        r_wide = measure_psf_fwhm(np.exp(-((rr - 30) ** 2 + (cc - 30) ** 2) / (2 * 6.0 ** 2)), gt_one)
        self.assertIsNotNone(r_narrow)
        self.assertIsNotNone(r_wide)
        self.assertGreater(r_wide, r_narrow)

    def test_border_margin_filters_edge_peaks(self):
        smap = np.zeros((270, 270), dtype=np.float32)
        smap[2, 2] = 5.0
        smap[135, 135] = 4.0
        c0 = extract_unthresholded_candidates(smap, min_separation_px=10, top_k=10, smooth_sigma=0.0, border_margin_px=0)
        c7 = extract_unthresholded_candidates(smap, min_separation_px=10, top_k=10, smooth_sigma=0.0, border_margin_px=7)
        coords0 = {(int(c.y), int(c.x)) for c in c0}
        coords7 = {(int(c.y), int(c.x)) for c in c7}
        self.assertIn((2, 2), coords0)
        self.assertIn((135, 135), coords0)
        self.assertNotIn((2, 2), coords7)
        self.assertIn((135, 135), coords7)

    def test_otsu_threshold_1d_bimodal_and_constant(self):
        bimodal = np.concatenate([np.full(500, 0.1), np.full(500, 0.9)])
        th = _otsu_threshold_1d(bimodal)
        self.assertGreater(th, 0.15)
        self.assertLess(th, 0.85)
        const_th = _otsu_threshold_1d(np.full(100, 0.42))
        self.assertAlmostEqual(const_th, 0.42, places=6)

    def test_detrend_l2_zero_gt_leakage_and_suite_integration(self):
        fmaps, metas, gts, cads = _make_synthetic_dataset(seed=31)
        d1 = compute_detrend_l2_score_maps(fmaps, ["c_te_1"])
        bad_gts = dict(gts)
        bad_gts["Corrosion"] = np.zeros_like(gts["Corrosion"])
        bad_gts["Corrosion"][0:20, 0:20] = 1
        d2 = compute_detrend_l2_score_maps(fmaps, ["c_te_1"])
        self.assertTrue(np.allclose(d1["c_te_1"], d2["c_te_1"]))

        out = run_standard_5task_suite(
            fmaps, metas, gts, cads,
            train_ids=["c_tr_1", "c_tr_2", "r_tr_1"],
            val_ids=["c_va_1", "r_va_1"],
            test_ids=["c_te_1", "r_te_1"],
            seed=42,
            run_few_shot=False,
            border_margin_px=7,
            hc_maps_by_scan=fmaps,
            include_detrend_l2=True,
        )
        self.assertIn("task2_unsupervised_detrend_l2", out)
        self.assertGreater(out["task2_unsupervised_detrend_l2"]["object_ap"], 0.8)
        self.assertIn("detrend_l2", out["task4_rivet_clutter_rejection"])
        self.assertGreater(out["task4_rivet_clutter_rejection"]["detrend_l2"]["rivet_auroc_mean"], 0.9)
        t3 = out["task3_object_detection"]
        self.assertIn("operating_pod_otsu", t3)
        self.assertGreaterEqual(t3["operating_pod_otsu"], 0.0)
        self.assertLessEqual(t3["operating_pod_otsu"], 1.0)


if __name__ == "__main__":
    unittest.main()
