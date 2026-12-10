"""
Executable research-invariant contract tests (CPU-only, <1s, zero TDMS disk I/O).

Replaces prose-only rules from AGENTS.md / GEMINI.md with deterministic assertions:
1. Pure SSL encoder contract: Encoder / Tokenizer signatures must never accept
   condition/ground-truth label arguments (sensor, waveform, liftoff, specimen, y, gt).
2. Multi-waveform & no hard-coded time slicing: DualDomainTokenizer and
   CrossConditionJEPA must process Square / Gaussian / Chirp waveforms and
   non-128 temporal lengths without fixed tau_0..tau_3 slicing.
3. FM38 fast synthetic guard: PairedPECTDataset stratified subsampling must cover
   multiple pairs when samples_per_epoch < coords_per_pair (never lock onto pair 0)
   and stay deterministic per (seed, epoch).
4. Knowledge graph seed integrity: knowledge/seed_causal.json is valid JSON with
   unique failure-mode IDs (including FM38), invariants, and well-formed edges.
5. Backward-compatibility defaults: CrossConditionConfig default flags stay OFF
   so legacy exp70/exp71 checkpoints load with strict=True.
"""

import inspect
import json
import os
import sys
import unittest

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.configs.config import CrossConditionConfig  # noqa: E402
from src.data.paired_dataset import PairedPECTDataset  # noqa: E402
from src.models.context_encoder import ContextEncoder  # noqa: E402
from src.models.cross_condition_jepa import CrossConditionJEPA  # noqa: E402
from src.models.tokenizer import DualDomainTokenizer  # noqa: E402

FORBIDDEN_SSL_PARAM_TOKENS = (
    "sensor",
    "waveform",
    "liftoff",
    "lift_off",
    "specimen",
    "label",
    "gt_mask",
    "target_y",
    "class_id",
)

SEED_CAUSAL_PATH = os.path.join(
    REPO_ROOT, "knowledge", "seed_causal.json"
)


class TestPureSSLEncoderContract(unittest.TestCase):
    """GEMINI.md §2: Encoder & Tokenizer must never ingest condition or GT labels."""

    def test_no_condition_or_label_arguments_in_encoder_signatures(self):
        targets = [
            DualDomainTokenizer.forward,
            ContextEncoder.forward,
            CrossConditionJEPA.forward,
            CrossConditionJEPA.extract_features,
        ]
        for fn in targets:
            params = list(inspect.signature(fn).parameters.keys())
            for p in params:
                p_low = p.lower()
                for forbidden in FORBIDDEN_SSL_PARAM_TOKENS:
                    self.assertNotIn(
                        forbidden,
                        p_low,
                        f"Pure SSL violation: {fn.__qualname__} exposes parameter '{p}'",
                    )


class TestMultiWaveformAndNoHardTimeSlicing(unittest.TestCase):
    """GEMINI.md §2: Dual-domain, multi-waveform, no hard-coded 128-sample slicing."""

    def test_tokenizer_handles_arbitrary_temporal_length_and_three_waveforms(self):
        for c_len in (64, 128):
            with self.subTest(temporal_samples=c_len):
                cfg = CrossConditionConfig(
                    embed_dim=32,
                    encoder_depth=1,
                    encoder_heads=4,
                    predictor_depth=1,
                    predictor_heads=4,
                    temporal_samples=c_len,
                    num_harmonics=8,
                )
                torch.manual_seed(42)
                model = CrossConditionJEPA(cfg).eval()

                t = torch.linspace(0.0, 1.0, c_len)
                square = torch.sign(torch.sin(2 * np.pi * 3 * t))
                gaussian = torch.exp(-((t - 0.35) / 0.12) ** 2)
                chirp = torch.sin(2 * np.pi * (2.0 + 10.0 * t) * t)

                waves = torch.stack([square, gaussian, chirp], dim=0)  # [3, C]
                x = waves.view(3, 1, 1, c_len).expand(3, 5, 5, c_len).clone()
                # Add tiny spatial variation so tokens are non-degenerate
                x[:, 2, 2, :] *= 1.15

                with torch.no_grad():
                    z1 = model.extract_features(x)
                    z2 = model.extract_features(x)

                self.assertEqual(z1.shape, (3, cfg.embed_dim * 2))
                self.assertTrue(torch.isfinite(z1).all(), "Non-finite features on synthetic waveforms")
                self.assertTrue(torch.allclose(z1, z2, atol=1e-6), "Inference features not deterministic")


class TestFM38FastSyntheticSubsampling(unittest.TestCase):
    """AGENTS.md FM38: samples_per_epoch < coords_per_pair must never lock to pair 0."""

    def _make_mock_dataset(self, num_pairs: int, coords_per_pair: int, samples_per_epoch: int, seed: int = 42):
        ds = object.__new__(PairedPECTDataset)
        ds.seed = seed
        ds.directed_pairs = [(i, (i + 1) % num_pairs) for i in range(num_pairs)]
        ds.coords_per_pair = coords_per_pair
        ds.total_exhaustive_samples = num_pairs * coords_per_pair
        ds.samples_per_epoch = samples_per_epoch
        ds.use_partitioning = False
        ds.stratified_subsampling = True
        ds.current_cycle_idx = -1
        ds.current_cycle_perm = None
        ds.active_indices = None
        return ds

    def test_capped_epoch_covers_all_pairs_when_budget_exceeds_pair_count(self):
        # 112 pairs x 18225 coords, capped at 512 < coords_per_pair
        ds = self._make_mock_dataset(num_pairs=112, coords_per_pair=18225, samples_per_epoch=512, seed=42)
        ds.set_epoch(1)
        self.assertEqual(len(ds.active_indices), 512)
        pair_ids = set((ds.active_indices // ds.coords_per_pair).tolist())
        self.assertEqual(len(pair_ids), 112, f"FM38 regression: only {len(pair_ids)}/112 pairs sampled")

    def test_tiny_smoke_budget_spreads_across_distinct_pairs(self):
        # Even when samples_per_epoch < num_pairs (e.g. 64 samples across 112 pairs),
        # stratified subsampling must hit 64 distinct pairs, never 1.
        ds = self._make_mock_dataset(num_pairs=112, coords_per_pair=4624, samples_per_epoch=64, seed=42)
        ds.set_epoch(1)
        pair_ids = set((ds.active_indices // ds.coords_per_pair).tolist())
        self.assertEqual(len(pair_ids), 64, f"FM38 regression: only {len(pair_ids)}/64 pairs sampled")

    def test_stratified_subsampling_is_deterministic_per_epoch(self):
        ds = self._make_mock_dataset(num_pairs=56, coords_per_pair=4624, samples_per_epoch=256, seed=7)
        ds.set_epoch(1)
        ep1_a = ds.active_indices.copy()
        ds.set_epoch(2)
        ep2 = ds.active_indices.copy()
        ds.set_epoch(1)
        ep1_b = ds.active_indices.copy()

        self.assertTrue(np.array_equal(ep1_a, ep1_b), "Same (seed, epoch) must produce identical indices")
        self.assertFalse(np.array_equal(ep1_a, ep2), "Distinct epochs must rotate sampled coordinates")


class TestKnowledgeGraphSeedIntegrity(unittest.TestCase):
    """AGENTS.md / GEMINI.md: causal graph seed stays valid and consistent."""

    def test_seed_causal_json_structure_and_unique_ids(self):
        self.assertTrue(os.path.isfile(SEED_CAUSAL_PATH), f"Missing {SEED_CAUSAL_PATH}")
        with open(SEED_CAUSAL_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        for key in ("hypotheses", "failures", "invariants", "edges"):
            self.assertIn(key, data, f"Missing top-level key '{key}' in seed_causal.json")
            self.assertGreater(len(data[key]), 0, f"Empty '{key}' in seed_causal.json")

        fm_ids = [item["id"] for item in data["failures"]]
        self.assertEqual(len(fm_ids), len(set(fm_ids)), "Duplicate FM IDs in seed_causal.json")
        self.assertIn("FM38", fm_ids, "FM38 missing from seed_causal.json")

        inv_ids = [item["id"] for item in data["invariants"]]
        self.assertEqual(len(inv_ids), len(set(inv_ids)), "Duplicate invariant IDs in seed_causal.json")

        for edge in data["edges"]:
            self.assertTrue(edge.get("src"), f"Edge missing src: {edge}")
            self.assertTrue(edge.get("dst"), f"Edge missing dst: {edge}")
            self.assertTrue(edge.get("rel"), f"Edge missing rel: {edge}")


class TestBackwardCompatibleConfigDefaults(unittest.TestCase):
    """AGENTS.md / GEMINI.md §1: experimental architecture/loss flags default OFF."""

    def test_legacy_defaults_unchanged(self):
        cfg = CrossConditionConfig()
        self.assertEqual(cfg.tokenizer_arch, "linear")
        self.assertEqual(cfg.spatial_pool_mode, "mean")
        self.assertFalse(cfg.global_bg_energy_anchor)
        self.assertFalse(cfg.decondition_encoder_with_ca)
        self.assertFalse(cfg.factorized_obs_target)
        self.assertFalse(cfg.inv_predictor)
        self.assertEqual(cfg.inv_weight, 0.0)
        self.assertEqual(cfg.anti_hijack_ratio, 0.0)
        self.assertEqual(cfg.pretrain_scope, "all_files")


if __name__ == "__main__":
    unittest.main(verbosity=2)
