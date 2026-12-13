"""Synthetic demonstration of the rectangle-loss value (latent factorisation).

Ground truth latent Y(c,p) = N(c) + S(p) + I(c,p) in R^16 with interaction
variance matched to the real DR ANOVA (condition ~40%, specimen ~4%,
interaction ~56% of variance). One cell (c*,p*) is held out per run.

Variants fit embeddings to the observed cells:
  free        : free Z(c,p), plain MSE fit only
  free_rect   : free Z(c,p) + lambda * rectangle loss over observed rectangles
  factorised  : Z(c,p) = A(c) + B(p) by construction (reference)

Held-out prediction for free variants uses the rectangle completion from
marginals: Z(c*,p0) + Z(c0,p*) - Z(c0,p0) (any fixed reference corner);
for factorised it is A(c*) + B(p*). Error is measured against the true
Y(c*,p*) including its interaction term (the irreducible floor).

Usage: python experiments/drivers/run_rect_synthetic.py
Output: experiments/restart/rect_synthetic.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
C, P, D = 27, 3, 16


def make_truth(rng):
    N = rng.randn(C, D) * 1.0
    S = rng.randn(P, D) * 0.32
    I = rng.randn(C, P, D) * 1.19
    Y = N[:, None, :] + S[None, :, :] + I
    return Y.astype(np.float32)


def rect_loss(Z, mask):
    # Vectorised mean squared third difference over rectangles fully inside
    # observed cells. R[c1,c2,p1,p2,:] = Z[c2,p2]-Z[c1,p2]-Z[c2,p1]+Z[c1,p1].
    R = (Z[None, :, None, :, :] - Z[:, None, None, :, :]
         - Z[None, :, :, None, :] + Z[:, None, :, None, :])
    m = torch.tensor(mask)
    valid = (m[:, None, :, None] & m[None, :, None, :] & m[:, None, None, :] & m[None, :, :, None])
    # c1!=c2 and p1!=p2 masks via broadcasting comparisons
    idx_c = torch.arange(C).reshape(C, 1, 1, 1)
    idx_p = torch.arange(P).reshape(1, 1, P, 1)
    valid = valid & (idx_c != torch.arange(C).reshape(1, C, 1, 1))
    valid = valid & (idx_p != torch.arange(P).reshape(1, 1, 1, P))
    return ((R ** 2).sum(-1) * valid).sum() / valid.sum().clamp(min=1)


def run_variant(Y, held, mode, steps=400, lr=0.05, lam=1.0, seed=0):
    torch.manual_seed(seed)
    Yt = torch.tensor(Y)
    mask = np.ones((C, P), dtype=bool)
    mask[held] = False
    mask_t = torch.tensor(mask)
    if mode == "factorised":
        A = torch.nn.Parameter(torch.randn(C, D) * 0.1)
        B = torch.nn.Parameter(torch.randn(P, D) * 0.1)
        params = [A, B]
        def getZ():
            return A[:, None, :] + B[None, :, :]
    else:
        Z = torch.nn.Parameter(torch.randn(C, P, D) * 0.1)
        params = [Z]
        def getZ():
            return Z
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        Zc = getZ()
        fit = ((Zc - Yt) ** 2).sum(-1)[mask_t].mean()
        loss = fit
        if mode == "free_rect":
            loss = fit + lam * rect_loss(Zc, mask)
        loss.backward()
        opt.step()
    with torch.no_grad():
        Zc = getZ().numpy()
    c_star, p_star = held
    if mode == "factorised":
        pred = Zc[c_star, p_star]
    else:
        c0 = next(c for c in range(C) if c != c_star)
        p0 = next(p for p in range(P) if p != p_star)
        pred = Zc[c_star, p0] + Zc[c0, p_star] - Zc[c0, p0]
    err = float(np.mean((pred - Y[c_star, p_star]) ** 2))
    inter_floor = float(np.mean((Y[c_star, p_star] - (Y.mean(axis=1)[c_star] + Y.mean(axis=0)[p_star] - Y.mean(axis=(0, 1)))) ** 2))
    return err, inter_floor


def main():
    rng = np.random.RandomState(42)
    Y = make_truth(rng)
    held_cells = [(int(rng.randint(C)), int(rng.randint(P))) for _ in range(9)]
    results = {}
    for mode in ["free", "free_rect", "factorised"]:
        errs, floors = [], []
        for i, held in enumerate(held_cells):
            e, f = run_variant(Y, held, mode, seed=i)
            errs.append(e); floors.append(f)
        results[mode] = {"heldout_mse_mean": float(np.mean(errs)), "interaction_floor_approx": float(np.mean(floors))}
    out_path = REPO / "experiments/restart/rect_synthetic.json"
    out_path.write_text(json.dumps(results, indent=1), encoding="utf-8")
    print(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
