"""Pre-flight verification tests for JEPA V2 Options 1, 2, 3 and source-only split."""

import glob
import os
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[4]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.PECT_JEPA.cross_condition.configs.config import CrossConditionConfig
from src.PECT_JEPA.cross_condition.data.split import (
    extract_file_metadata,
    get_canonical_train_val_test_splits,
)
from src.PECT_JEPA.cross_condition.evaluation.cscan_extractor import CScanFeatureExtractor
from src.PECT_JEPA.cross_condition.models.cross_condition_jepa import CrossConditionJEPA


def _make_cfg(**overrides) -> CrossConditionConfig:
    defaults = dict(
        embed_dim=64,
        encoder_depth=2,
        encoder_heads=4,
        predictor_depth=2,
        predictor_heads=4,
        temporal_samples=128,
        num_harmonics=16,
        contiguous_masking=True,
        pred_loss_type="normalized_l1",
        inv_weight=0.5,
        inv_predictor=True,
    )
    defaults.update(overrides)
    return CrossConditionConfig(**defaults)


def _synthetic_batch(batch_size: int = 4, c_len: int = 128, seed: int = 7):
    gen = torch.Generator().manual_seed(seed)
    t = torch.linspace(0.0, 1.0, c_len).view(1, 1, 1, c_len)
    base_a = torch.sin(2.0 * np.pi * 3.0 * t) + 0.3 * torch.cos(2.0 * np.pi * 7.0 * t)
    base_b = torch.sin(2.0 * np.pi * 5.0 * t + 0.4) - 0.25 * torch.exp(-4.0 * t)
    noise_a = 0.05 * torch.randn((batch_size, 5, 5, c_len), generator=gen)
    noise_b = 0.05 * torch.randn((batch_size, 5, 5, c_len), generator=gen)
    x_a = base_a + noise_a
    x_b = base_b + noise_b
    ref_a = base_a.expand(batch_size, 5, 5, c_len) + 0.01 * torch.randn((batch_size, 5, 5, c_len), generator=gen)
    ref_b = base_b.expand(batch_size, 5, 5, c_len) + 0.01 * torch.randn((batch_size, 5, 5, c_len), generator=gen)
    scan_id = torch.arange(batch_size) % 2
    return x_a, x_b, ref_b, ref_a, scan_id


class TestJEPAV2Options(unittest.TestCase):
    def test_default_off_strict_state_dict_parity(self):
        cfg = CrossConditionConfig()
        self.assertEqual(cfg.tokenizer_arch, "linear")
        self.assertEqual(cfg.spatial_pool_mode, "mean")
        self.assertFalse(cfg.decondition_encoder_with_ca)
        self.assertFalse(cfg.factorized_obs_target)
        self.assertEqual(cfg.pretrain_scope, "all_files")

        m1 = CrossConditionJEPA(cfg)
        m2 = CrossConditionJEPA(cfg)
        self.assertIsNone(m1.ca_decond_proj)
        self.assertIsNone(m1.obs_forward_head)
        self.assertIsNone(m1.tokenizer.energy_proj)
        self.assertIsNone(m1.tokenizer.time_sub_norm)
        self.assertEqual(list(m1.state_dict().keys()), list(m2.state_dict().keys()))
        m2.load_state_dict(m1.state_dict(), strict=True)

    def test_determinism_all_options(self):
        x_a, x_b, ref_b, ref_a, scan_id = _synthetic_batch()
        opt_cfgs = [
            _make_cfg(tokenizer_arch="linear"),
            _make_cfg(tokenizer_arch="wiener_rtf", wiener_rtf_lam=1e-3),
            _make_cfg(tokenizer_arch="wiener_rtf_hybrid", wiener_rtf_lam=1e-3, spatial_pool_mode="center_diff_r3"),
            _make_cfg(
                tokenizer_arch="wiener_rtf_hybrid",
                wiener_rtf_lam=1e-3,
                spatial_pool_mode="center_diff_r3",
                factorized_obs_target=True,
                obs_target_weight=0.25,
            ),
            _make_cfg(tokenizer_arch="linear", decondition_encoder_with_ca=True),
            _make_cfg(tokenizer_arch="linear", factorized_obs_target=True, obs_target_weight=0.25),
        ]
        for cfg in opt_cfgs:
            torch.manual_seed(42)
            m1 = CrossConditionJEPA(cfg).eval()
            torch.manual_seed(42)
            m2 = CrossConditionJEPA(cfg).eval()

            torch.manual_seed(123)
            out1 = m1(x_a, x_b, ref_b, ref_a=ref_a, scan_id=scan_id, scan_id_b=scan_id)
            torch.manual_seed(123)
            out2 = m2(x_a, x_b, ref_b, ref_a=ref_a, scan_id=scan_id, scan_id_b=scan_id)

            self.assertTrue(torch.allclose(out1["total_loss"], out2["total_loss"], atol=1e-6))
            self.assertTrue(torch.allclose(out1["obs_loss"], out2["obs_loss"], atol=1e-6))

            f1 = m1.extract_features(x_a, ref_patch=ref_a)
            f2 = m2.extract_features(x_a, ref_patch=ref_a)
            self.assertTrue(torch.allclose(f1, f2, atol=1e-6))

    def test_r2d_constant_scan_and_ca_swap_invariance(self):
        t = np.linspace(0.0, 1.0, 128, dtype=np.float32)
        wave_a = (np.sin(2.0 * np.pi * 4.0 * t) + 0.5 * np.cos(2.0 * np.pi * 9.0 * t)).astype(np.float32)
        wave_b = (np.sin(2.0 * np.pi * 7.0 * t) - 0.4 * np.exp(-3.0 * t)).astype(np.float32)
        cscan_const = np.broadcast_to(wave_a[None, None, :], (30, 30, 128)).copy()

        opt_cfgs = [
            _make_cfg(tokenizer_arch="linear"),
            _make_cfg(tokenizer_arch="wiener_rtf", wiener_rtf_lam=1e-3),
            _make_cfg(tokenizer_arch="wiener_rtf_hybrid", wiener_rtf_lam=1e-3, spatial_pool_mode="center_diff_r3"),
            _make_cfg(
                tokenizer_arch="wiener_rtf_hybrid",
                wiener_rtf_lam=1e-3,
                spatial_pool_mode="center_diff_r3",
                factorized_obs_target=True,
                obs_target_weight=0.25,
            ),
            _make_cfg(tokenizer_arch="linear", decondition_encoder_with_ca=True),
            _make_cfg(tokenizer_arch="linear", factorized_obs_target=True),
        ]
        device = torch.device("cpu")
        for cfg in opt_cfgs:
            torch.manual_seed(42)
            model = CrossConditionJEPA(cfg).eval()
            if model.ca_decond_proj is not None:
                # Simulate post-training non-zero ca_decond_proj weights and verify
                # multiplicative-only gating still preserves R2d = 0 on constant scans.
                with torch.no_grad():
                    model.ca_decond_proj[2].weight.fill_(0.05)
                    model.ca_decond_proj[2].bias.fill_(0.1)

            extractor = CScanFeatureExtractor(model=model, device=device, batch_size=512, use_amp=False)
            feat_map = extractor.extract_full_cscan(cscan_const)
            spatial_var = float(np.var(feat_map, axis=(0, 1)).max())
            self.assertLess(spatial_var, 1e-5, f"R2d constant scan spatial_var={spatial_var} for {cfg}")

            # Swapping ref_patch (c_A / background signature) on constant x_const
            # must still yield zero spatial variance across patches.
            x_const = torch.from_numpy(wave_a).view(1, 1, 1, 128).expand(16, 5, 5, 128).clone()
            ref_swap = torch.from_numpy(wave_b).view(1, 1, 1, 128).expand(16, 5, 5, 128).clone()
            feats_swap = model.extract_features(x_const, ref_patch=ref_swap)
            swap_spatial_var = float(feats_swap.var(dim=0, unbiased=False).max().item())
            self.assertLess(swap_spatial_var, 1e-6, f"R2d c_A-swap spatial_var={swap_spatial_var} for {cfg}")

    def test_grad_flow_and_cuda_amp_finite(self):
        use_cuda = torch.cuda.is_available()
        device = torch.device("cuda" if use_cuda else "cpu")
        x_a, x_b, ref_b, ref_a, scan_id = _synthetic_batch(batch_size=8)
        x_a, x_b, ref_b, ref_a, scan_id = (
            x_a.to(device),
            x_b.to(device),
            ref_b.to(device),
            ref_a.to(device),
            scan_id.to(device),
        )

        opt_cfgs = [
            ("opt0", _make_cfg(tokenizer_arch="linear")),
            ("opt1", _make_cfg(tokenizer_arch="wiener_rtf", wiener_rtf_lam=1e-3)),
            ("opt1h", _make_cfg(tokenizer_arch="wiener_rtf_hybrid", wiener_rtf_lam=1e-3, spatial_pool_mode="center_diff_r3")),
            (
                "opt1h_plus_opt3",
                _make_cfg(
                    tokenizer_arch="wiener_rtf_hybrid",
                    wiener_rtf_lam=1e-3,
                    spatial_pool_mode="center_diff_r3",
                    factorized_obs_target=True,
                    obs_target_weight=0.25,
                ),
            ),
            ("opt2", _make_cfg(tokenizer_arch="linear", decondition_encoder_with_ca=True)),
            ("opt3", _make_cfg(tokenizer_arch="linear", factorized_obs_target=True, obs_target_weight=0.25)),
        ]
        for name, cfg in opt_cfgs:
            # 1) Strict FP32 gradient check on every step
            torch.manual_seed(42)
            m32 = CrossConditionJEPA(cfg).to(device).train()
            opt32 = torch.optim.AdamW([p for p in m32.parameters() if p.requires_grad], lr=1e-3)
            for _ in range(2):
                opt32.zero_grad(set_to_none=True)
                out32 = m32(x_a, x_b, ref_b, ref_a=ref_a, scan_id=scan_id, scan_id_b=scan_id)
                loss32 = out32["total_loss"]
                self.assertTrue(bool(torch.isfinite(loss32).item()), f"{name} FP32 loss non-finite")
                loss32.backward()
                for pname, p in m32.named_parameters():
                    if not p.requires_grad:
                        self.assertIsNone(p.grad, f"{name} target_encoder param {pname} got grad")
                    elif p.grad is not None:
                        self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"{name} FP32 non-finite grad in {pname}")
                spec_grads = [p.grad for p in m32.spec_cond_proj.parameters() if p.grad is not None]
                self.assertTrue(len(spec_grads) > 0, f"{name} spec_cond_proj got None grad")
                if name == "opt2":
                    ca_grads = [p.grad for p in m32.ca_decond_proj.parameters() if p.grad is not None]
                    self.assertTrue(len(ca_grads) > 0, "opt2 ca_decond_proj got None grad")
                if name in ("opt3", "opt1h_plus_opt3"):
                    obs_grads = [p.grad for p in m32.obs_forward_head.parameters() if p.grad is not None]
                    self.assertTrue(len(obs_grads) > 0, f"{name} obs_forward_head got None grad")
                opt32.step()

            # 2) CUDA AMP + GradScaler stability (matching trainer finite-grad guard)
            if use_cuda:
                torch.manual_seed(42)
                m_amp = CrossConditionJEPA(cfg).to(device).train()
                opt_amp = torch.optim.AdamW([p for p in m_amp.parameters() if p.requires_grad], lr=1e-3)
                scaler = torch.amp.GradScaler("cuda", enabled=True)
                valid_steps = 0
                for _ in range(6):
                    opt_amp.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=True):
                        out_a = m_amp(x_a, x_b, ref_b, ref_a=ref_a, scan_id=scan_id, scan_id_b=scan_id)
                        loss_a = out_a["total_loss"]
                    self.assertTrue(bool(torch.isfinite(loss_a).item()), f"{name} AMP loss non-finite")
                    scaler.scale(loss_a).backward()
                    scaler.unscale_(opt_amp)
                    grads_ok = all(
                        bool(torch.isfinite(p.grad).all().item())
                        for p in m_amp.parameters()
                        if p.grad is not None
                    )
                    if grads_ok:
                        valid_steps += 1
                        scaler.step(opt_amp)
                    else:
                        opt_amp.zero_grad(set_to_none=True)
                    scaler.update()
                self.assertGreaterEqual(valid_steps, 2, f"{name} too many AMP overflows ({valid_steps}/6)")
                for pname, p in m_amp.named_parameters():
                    self.assertTrue(bool(torch.isfinite(p).all().item()), f"{name} AMP param {pname} non-finite")

        # Zero-patch numerical safety check on wiener_rtf & wiener_rtf_hybrid under AMP
        for arch in ("wiener_rtf", "wiener_rtf_hybrid"):
            model_w = CrossConditionJEPA(_make_cfg(tokenizer_arch=arch)).to(device).train()
            z = torch.zeros_like(x_a)
            with torch.amp.autocast("cuda", enabled=use_cuda):
                out_z = model_w(z, z, z, ref_a=z, scan_id=scan_id, scan_id_b=scan_id)
            out_z["total_loss"].backward()
            for pname, p in model_w.named_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"{arch} zero patch NaN grad in {pname}")

    def test_cross_specimen_source_only_16_files_no_leak(self):
        data_dir = _REPO_ROOT / "data"
        if not data_dir.exists():
            self.skipTest("data/ directory not present")
        all_tdms = sorted(glob.glob(os.path.join(str(data_dir), "**", "*.tdms"), recursive=True))
        all_tdms = [f for f in all_tdms if not f.endswith("_index.tdms") and "checkpoint" not in f]
        if len(all_tdms) != 81:
            self.skipTest(f"Expected 81 TDMS files, found {len(all_tdms)}")

        splits = get_canonical_train_val_test_splits(all_tdms, split_mode="cross_specimen", seed=42)
        self.assertEqual(len(splits["train"]), 12)
        self.assertEqual(len(splits["val"]), 4)
        self.assertEqual(len(splits["test"]), 65)

        pretrain_pool = sorted(set(list(splits["train"]) + list(splits["val"])))
        self.assertEqual(len(pretrain_pool), 16)
        self.assertTrue(set(pretrain_pool).isdisjoint(set(splits["test"])))

        for p in pretrain_pool:
            meta = extract_file_metadata(p)
            self.assertIn(meta["specimen"], ("Corrosion", "Rivet_v1"))
            self.assertIn(meta["sensor"], ("Hall_Air_Core", "Hall_Pot_Core"))
            self.assertIn(meta["waveform"], ("Square", "Gaussian"))
            self.assertIn(meta["liftoff"], ("z1", "z3"))

    def test_paired_dataset_stratified_subsampling_covers_all_pairs(self):
        data_dir = _REPO_ROOT / "data"
        if not data_dir.exists():
            self.skipTest("data/ directory not present")
        all_tdms = sorted(glob.glob(os.path.join(str(data_dir), "**", "*.tdms"), recursive=True))
        all_tdms = [f for f in all_tdms if not f.endswith("_index.tdms") and "checkpoint" not in f]
        if len(all_tdms) != 81:
            self.skipTest(f"Expected 81 TDMS files, found {len(all_tdms)}")

        from src.PECT_JEPA.cross_condition.data.paired_dataset import PairedPECTDataset

        splits = get_canonical_train_val_test_splits(all_tdms, split_mode="cross_specimen", seed=42)
        pretrain_pool = sorted(set(list(splits["train"]) + list(splits["val"])))

        # Cross-condition directed pairs (112 pairs across 16 files), capped at 512 < coords_per_pair=18225
        ds_cross = PairedPECTDataset(
            file_paths=pretrain_pool,
            grid_stride=2,
            samples_per_epoch=512,
            star_radii=(2, 4, 7),
            self_pairs=False,
            seed=42,
        )
        self.assertEqual(len(ds_cross), 512)
        self.assertEqual(len(ds_cross.directed_pairs), 112)
        idx_ep1_a = ds_cross.active_indices.copy()
        pairs_ep1 = set((idx_ep1_a // ds_cross.coords_per_pair).tolist())
        self.assertEqual(len(pairs_ep1), 112)

        # Determinism: same epoch reproduces bit-identical active_indices; epoch 2 differs
        ds_cross.set_epoch(2)
        idx_ep2 = ds_cross.active_indices.copy()
        self.assertFalse(np.array_equal(idx_ep1_a, idx_ep2))
        ds_cross.set_epoch(1)
        idx_ep1_b = ds_cross.active_indices.copy()
        self.assertTrue(np.array_equal(idx_ep1_a, idx_ep1_b))

        # Self-pairs (16 pairs across 16 files)
        ds_self = PairedPECTDataset(
            file_paths=pretrain_pool,
            grid_stride=2,
            samples_per_epoch=512,
            star_radii=(2, 4, 7),
            self_pairs=True,
            seed=42,
        )
        self.assertEqual(len(ds_self), 512)
        self.assertEqual(len(ds_self.directed_pairs), 16)
        pairs_self = set((ds_self.active_indices // ds_self.coords_per_pair).tolist())
        self.assertEqual(len(pairs_self), 16)


if __name__ == "__main__":
    unittest.main()
