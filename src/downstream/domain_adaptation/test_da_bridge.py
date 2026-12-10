"""
Deterministic Verification Tests for Closed-form CORAL and DANN N0/N1 (WO-20261029-DA T1).
"""

import os
import sys
import numpy as np
import torch
import copy

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.downstream.domain_adaptation.da_bridge import (
    ClosedFormCORAL,
    DANNResidualModule,
    train_dann_model,
)


def test_closed_form_coral():
    rng = np.random.RandomState(42)
    d = 16
    n_s, n_t = 300, 400

    # 1. Identity test: source == target
    X_same = rng.randn(n_s, d) * 2.0 + 1.0
    coral_id = ClosedFormCORAL(ridge=1e-2).fit(X_same, X_same)
    X_trans = coral_id.transform_source(X_same)
    max_diff = np.max(np.abs(X_trans - X_same))
    assert max_diff < 1e-4, f"Identity test failed, max diff = {max_diff}"
    print(f"[PASS] CORAL Identity test: max diff = {max_diff:.6e}")

    # 2. Alignment test: source to shifted target
    mu_s_true = np.ones(d) * 2.0
    mu_t_true = np.ones(d) * -3.0
    cov_s_scale = 3.0
    cov_t_scale = 0.5

    Xs = rng.randn(n_s, d) * cov_s_scale + mu_s_true
    Xt = rng.randn(n_t, d) * cov_t_scale + mu_t_true

    coral = ClosedFormCORAL(ridge=1e-3).fit(Xs, Xt)
    Xs_aligned = coral.transform_source(Xs)
    assert Xs_aligned.shape == Xs.shape
    assert np.all(np.isfinite(Xs_aligned))

    # Transformed source should match target mean and covariance scale
    mean_aligned = np.mean(Xs_aligned, axis=0)
    mean_target = np.mean(Xt, axis=0)
    assert np.allclose(mean_aligned, mean_target, atol=1e-3)

    cov_aligned = np.cov(Xs_aligned, rowvar=False)
    cov_target = np.cov(Xt, rowvar=False)
    # Check trace alignment
    tr_ratio = np.trace(cov_aligned) / np.trace(cov_target)
    assert abs(tr_ratio - 1.0) < 0.1, f"Trace ratio: {tr_ratio}"
    print(f"[PASS] CORAL Mean and Covariance alignment verified (trace ratio = {tr_ratio:.4f})")

    # 3. Near singular test: collinear dimensions
    Xs_singular = np.repeat(Xs[:, :2], d // 2, axis=1)
    coral_sing = ClosedFormCORAL(ridge=1e-2).fit(Xs_singular, Xt)
    Xs_sing_aligned = coral_sing.transform_source(Xs_singular)
    assert np.all(np.isfinite(Xs_sing_aligned))
    print("[PASS] CORAL Near-singular covariance handled safely via ridge loading.")


def test_dann_n0_vs_n1():
    rng = np.random.RandomState(42)
    d = 16
    n = 200

    X_src_task = rng.randn(n, d).astype(np.float32)
    y_src_task = np.array([1 if i < n // 2 else 0 for i in range(n)], dtype=np.int64)
    X_src_dom = rng.randn(n, d).astype(np.float32)

    X_tgt_dom1 = rng.randn(n, d).astype(np.float32) + 2.0
    X_tgt_dom2 = rng.randn(n, d).astype(np.float32) - 5.0

    # 1. N0 test (lambda = 0): target features must have ZERO effect on source predictions
    model_n0_1, meta_n0_1 = train_dann_model(
        X_src_task, y_src_task, X_src_dom, X_tgt_dom1,
        in_dim=d, lambda_align=0.0, seed=42, warmup_steps=10, adapt_steps=10, batch_size=32
    )
    model_n0_2, meta_n0_2 = train_dann_model(
        X_src_task, y_src_task, X_src_dom, X_tgt_dom2,
        in_dim=d, lambda_align=0.0, seed=42, warmup_steps=10, adapt_steps=10, batch_size=32
    )

    preds_1 = model_n0_1.predict_proba(X_src_task)
    preds_2 = model_n0_2.predict_proba(X_src_task)
    max_n0_diff = np.max(np.abs(preds_1 - preds_2))
    assert max_n0_diff < 1e-6, f"N0 target isolation failed: max diff = {max_n0_diff}"
    print(f"[PASS] DANN N0 (lambda=0) target isolation verified: max pred diff = {max_n0_diff:.6e}")

    # 2. N1 test (lambda > 0): target features MUST affect adapter training
    model_n1, meta_n1 = train_dann_model(
        X_src_task, y_src_task, X_src_dom, X_tgt_dom1,
        in_dim=d, lambda_align=0.5, seed=42, warmup_steps=10, adapt_steps=10, batch_size=32
    )
    preds_n1 = model_n1.predict_proba(X_src_task)
    diff_n0_n1 = np.max(np.abs(preds_1 - preds_n1))
    assert diff_n0_n1 > 1e-4, f"N1 alignment had no effect: diff = {diff_n0_n1}"
    assert meta_n1["final_adapter_grad_norm"] > 0.0
    print(f"[PASS] DANN N1 (lambda>0) active alignment verified: diff vs N0 = {diff_n0_n1:.6e}, grad norm = {meta_n1['final_adapter_grad_norm']:.4f}")


if __name__ == "__main__":
    test_closed_form_coral()
    test_dann_n0_vs_n1()
    print("\nALL T1 UNIT TESTS PASSED DETERMINISTICALLY.")
