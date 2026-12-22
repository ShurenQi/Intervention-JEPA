#!/usr/bin/env python3
"""Minimal CPU Quickstart for Intervention JEPA (zero external datasets required).

Demonstrates both core mechanisms from:
  "Representing and Intervening: A Theory of Dynamic Invariance in World Models"

using the real numerical core in ``worldrep.methods.intervention``:
  1. Within-representation dynamic invariance (Propositions 3, 4, 6; Tables 2-3, Fig. 6):
     - Closed-form shared orthogonal connection R_g via ``orthogonal_fit`` (Eq. 21)
     - Joint first-order objective ``L_fit^(1)`` + ``L_nd^(1)`` via ``first_order_objective``
     - O(1/n) finite-sample excess risk e_risk(n) & operator error e_op(n) (Eqs. 22-23)
     - Zero-shot compositionality on unseen composite paths R_{g2} R_{g1}
  2. Cross-representation Platonic consistency via symmetry breaking (Propositions 7-8; Fig. 4):
     - State-only (zeroth-order) matching leaves orthogonal ambiguity W_* Q
     - Shared interventional connections (R_{g,1}, R_{g,2}) break the symmetry and lock in W_*

Run:
    python examples/minimal_intervention_jepa.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from worldrep.methods import (
    first_order_objective,
    orthogonal_fit,
    orthogonal_relation,
    transport,
)


def _random_orthogonal(dim, generator):
    q, r = torch.linalg.qr(torch.randn(dim, dim, generator=generator))
    signs = torch.sign(torch.diag(r))
    signs[signs == 0] = 1.0
    return q * signs.unsqueeze(0)


def _rotation_block(dim, angle, i=0, j=1):
    mat = torch.eye(dim)
    c, s = math.cos(angle), math.sin(angle)
    mat[i, i], mat[i, j] = c, -s
    mat[j, i], mat[j, j] = s, c
    return mat


def demo_within_representation(seed=0):
    """Part 1: Closed-form R_g, O(1/n) learnability, and zero-shot compositionality."""
    print("=" * 72)
    print("PART 1 | Within-Representation: Shared Orthogonal Connection & Learnability")
    print("=" * 72)
    gen = torch.Generator().manual_seed(seed)
    dim = 16

    # Ground-truth encoder gauge Q0 and two non-commuting physical interventions g1, g2
    gauge = _random_orthogonal(dim, gen)
    r_g1_true = gauge @ _rotation_block(dim, math.pi / 2, 0, 1) @ gauge.T
    r_g2_true = gauge @ _rotation_block(dim, math.pi / 3, 1, 2) @ gauge.T
    r_comp_true = r_g2_true @ r_g1_true  # Unseen composite path g2 o g1

    # Held-out evaluation pool
    u_dev = torch.randn(1024, dim, generator=gen)
    noise_std = 0.08
    u_dev_g1 = u_dev @ r_g1_true.T + noise_std * torch.randn(1024, dim, generator=gen)
    u_dev_comp = u_dev @ r_comp_true.T

    var_g1 = u_dev_g1.var(dim=0, unbiased=False).sum().item()
    ref_risk = ((u_dev @ r_g1_true.T - u_dev_g1).pow(2).sum(dim=-1).mean().item())

    # 1a. Finite-sample statistical learnability (Proposition 4, Fig. 6: e_risk(n), e_op(n))
    print("\n[1a] Finite-sample learnability of R_g (Proposition 4 / Fig. 6):")
    print(f"     {'n':>6} | {'e_risk(n) (Eq. 22)':>18} | {'e_op(n) (Eq. 23)':>18} | {'n * e_risk(n)':>14}")
    print("     " + "-" * 64)
    u_pool = torch.randn(1024, dim, generator=gen)
    u_pool_g1 = u_pool @ r_g1_true.T + noise_std * torch.randn(1024, dim, generator=gen)
    u_pool_g2 = u_pool @ r_g2_true.T + noise_std * torch.randn(1024, dim, generator=gen)

    r_g1_hat = None
    for n in (32, 64, 128, 256, 512, 1024):
        cross = (u_pool_g1[:n].T @ u_pool[:n]) / n
        r_hat = orthogonal_fit(cross)
        r_g1_hat = r_hat
        pred = transport(u_dev, r_hat)
        heldout_risk = (pred - u_dev_g1).pow(2).sum(dim=-1).mean().item()
        e_risk = max(0.0, (heldout_risk - ref_risk) / var_g1)
        e_op = (
            ((pred - u_dev @ r_g1_true.T).pow(2).sum(dim=-1).mean().item())
            / u_dev.pow(2).sum(dim=-1).mean().item()
        )
        print(f"     {n:>6} | {e_risk:>18.6f} | {e_op:>18.6f} | {n * e_risk:>14.4f}")

    # 1b. Zero-shot compositionality (Proposition 6 / Table 3)
    r_g2_hat = orthogonal_fit((u_pool_g2.T @ u_pool) / len(u_pool))
    pred_comp = transport(transport(u_dev, r_g1_hat), r_g2_hat)
    coord_err = (u_dev - u_dev_comp).pow(2).sum(dim=-1).mean().item() / var_g1
    ours_err = (pred_comp - u_dev_comp).pow(2).sum(dim=-1).mean().item() / var_g1
    reduction = 100.0 * (1.0 - ours_err / coord_err)
    print("\n[1b] Zero-shot compositionality on unseen path g2 o g1 (Proposition 6 / Table 3):")
    print(f"     Coordinate baseline (U -> U) : e_geo = {coord_err:.4f}")
    print(f"     Intervention JEPA (R2 R1 U)  : e_geo = {ours_err:.4f}  (reduction: {reduction:.1f}%)")

    # 1c. Joint first-order objective step (Definition 6 / Algorithm 1)
    encoder = nn.Linear(dim, dim, bias=False)
    readout = nn.Linear(dim, 4)
    y0 = torch.randint(0, 4, (64,), generator=gen)
    yg = (y0 + 1) % 4
    x0 = torch.randn(64, dim, generator=gen)
    xg = x0 @ r_g1_true.T
    u0, ug = encoder(x0), encoder(xg)
    r_step = orthogonal_fit((ug.detach().T @ u0.detach()) / len(x0))
    fit1, nd1 = first_order_objective(
        u0,
        ug,
        r_step,
        readout,
        feature_error=lambda pred, tgt: F.mse_loss(pred, tgt),
        outcome_error=lambda logits, label: F.cross_entropy(logits, label),
        source_outcome=(y0,),
        target_outcome=(yg,),
    )
    (fit1 + nd1).backward()
    grad_norm = encoder.weight.grad.norm().item()
    print("\n[1c] Joint first-order objective step (Definition 6 / Algorithm 1):")
    print(f"     L_fit^(1) = {fit1.item():.4f} | L_nd^(1) = {nd1.item():.4f} | ||grad_E||_F = {grad_norm:.4f}")
    return dict(e_geo_reduction_pct=reduction, fit1=fit1.item(), nd1=nd1.item())


def demo_symmetry_breaking(seed=1):
    """Part 2: Cross-representation Platonic consistency via symmetry breaking (Fig. 4)."""
    print("\n" + "=" * 72)
    print("PART 2 | Cross-Representation: Platonic Consistency via Symmetry Breaking")
    print("=" * 72)
    gen = torch.Generator().manual_seed(seed)
    dim = 12
    n = 512

    # Isotropic latent sphere Z1 and modality-2 representation Z2 = Z1 W_*^T
    z1 = F.normalize(torch.randn(n, dim, generator=gen), dim=-1)
    w_star = _random_orthogonal(dim, gen)
    z2 = z1 @ w_star.T

    # A non-trivial orthogonal symmetry Q != I preserves the isotropic state distribution
    q_sym = _rotation_block(dim, math.pi / 2, 0, 1)
    w_ambiguous = w_star @ q_sym

    # Shared physical intervention g acts in a non-commuting plane (1, 2)
    r_world = _rotation_block(dim, math.pi / 2, 1, 2)
    z1_g = z1 @ r_world.T
    z2_g = z1_g @ w_star.T

    # Estimate each modality's shared orthogonal connection independently via orthogonal_relation
    r_g1 = orthogonal_relation(z1, z1_g)
    r_g2 = orthogonal_relation(z2, z2_g)

    # Compare zeroth-order state-cloud geometry vs. first-order operator equivariance
    # (On a sphere, pairwise Gram matrices / isotropic clouds are invariant under W_* Q)
    gram_err_true = (
        (z1 @ w_star.T) @ (z1 @ w_star.T).T - z2 @ z2.T
    ).norm().item()
    gram_err_ambig = (
        (z1 @ w_ambiguous.T) @ (z1 @ w_ambiguous.T).T - z2 @ z2.T
    ).norm().item()

    equiv_err_true = (w_star @ r_g1 - r_g2 @ w_star).norm().item()
    equiv_err_ambig = (w_ambiguous @ r_g1 - r_g2 @ w_ambiguous).norm().item()

    print("\nComparing candidate alignments W_* (true) vs. W_* Q (symmetry-rotated):")
    print(f"  Zeroth-order state Gram mismatch   | W_*: {gram_err_true:.2e}  vs.  W_* Q: {gram_err_ambig:.2e}  (ambiguous!)")
    print(f"  First-order equivariance ||WR1-R2W|| | W_*: {equiv_err_true:.2e}  vs.  W_* Q: {equiv_err_ambig:.4f}  (symmetry broken!)")
    print("\nConclusion: Shared interventional connections reject W_* Q and lock in W_* (Props. 7-8, Fig. 4).")
    return dict(equiv_err_true=equiv_err_true, equiv_err_ambig=equiv_err_ambig)


def main():
    r1 = demo_within_representation()
    r2 = demo_symmetry_breaking()
    assert r1["e_geo_reduction_pct"] > 95.0
    assert r2["equiv_err_true"] < 1e-4 and r2["equiv_err_ambig"] > 0.5
    print("\nAll quickstart assertions passed.")


if __name__ == "__main__":
    main()
