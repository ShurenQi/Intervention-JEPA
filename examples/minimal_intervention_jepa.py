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
    print("Within-representation: shared orthogonal connection and learnability")
    gen = torch.Generator().manual_seed(seed)
    dim = 16

    gauge = _random_orthogonal(dim, gen)
    r_g1_true = gauge @ _rotation_block(dim, math.pi / 2, 0, 1) @ gauge.T
    r_g2_true = gauge @ _rotation_block(dim, math.pi / 3, 1, 2) @ gauge.T
    r_comp_true = r_g2_true @ r_g1_true

    u_dev = torch.randn(1024, dim, generator=gen)
    noise_std = 0.08
    u_dev_g1 = u_dev @ r_g1_true.T + noise_std * torch.randn(1024, dim, generator=gen)
    u_dev_comp = u_dev @ r_comp_true.T

    var_g1 = u_dev_g1.var(dim=0, unbiased=False).sum().item()
    ref_risk = ((u_dev @ r_g1_true.T - u_dev_g1).pow(2).sum(dim=-1).mean().item())

    print(f"  {'n':>6}  {'e_risk(n)':>12}  {'e_op(n)':>12}  {'n * e_risk(n)':>14}")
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
        print(f"  {n:>6}  {e_risk:>12.6f}  {e_op:>12.6f}  {n * e_risk:>14.4f}")

    r_g2_hat = orthogonal_fit((u_pool_g2.T @ u_pool) / len(u_pool))
    pred_comp = transport(transport(u_dev, r_g1_hat), r_g2_hat)
    coord_err = (u_dev - u_dev_comp).pow(2).sum(dim=-1).mean().item() / var_g1
    ours_err = (pred_comp - u_dev_comp).pow(2).sum(dim=-1).mean().item() / var_g1
    reduction = 100.0 * (1.0 - ours_err / coord_err)
    print(f"Compositionality (g2 o g1): coordinate e_geo={coord_err:.4f}, ours e_geo={ours_err:.4f} (-{reduction:.1f}%)")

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
    print(f"Joint step: L_fit^(1)={fit1.item():.4f}, L_nd^(1)={nd1.item():.4f}, grad_norm={grad_norm:.4f}")
    return dict(e_geo_reduction_pct=reduction, fit1=fit1.item(), nd1=nd1.item())


def demo_symmetry_breaking(seed=1):
    print("\nCross-representation: Platonic consistency via symmetry breaking")
    gen = torch.Generator().manual_seed(seed)
    dim = 12
    n = 512

    z1 = F.normalize(torch.randn(n, dim, generator=gen), dim=-1)
    w_star = _random_orthogonal(dim, gen)
    z2 = z1 @ w_star.T

    q_sym = _rotation_block(dim, math.pi / 2, 0, 1)
    w_ambiguous = w_star @ q_sym

    r_world = _rotation_block(dim, math.pi / 2, 1, 2)
    z1_g = z1 @ r_world.T
    z2_g = z1_g @ w_star.T

    r_g1 = orthogonal_relation(z1, z1_g)
    r_g2 = orthogonal_relation(z2, z2_g)

    gram_err_true = (
        (z1 @ w_star.T) @ (z1 @ w_star.T).T - z2 @ z2.T
    ).norm().item()
    gram_err_ambig = (
        (z1 @ w_ambiguous.T) @ (z1 @ w_ambiguous.T).T - z2 @ z2.T
    ).norm().item()

    equiv_err_true = (w_star @ r_g1 - r_g2 @ w_star).norm().item()
    equiv_err_ambig = (w_ambiguous @ r_g1 - r_g2 @ w_ambiguous).norm().item()

    print(f"  Zeroth-order Gram mismatch: W_*={gram_err_true:.2e}, W_*Q={gram_err_ambig:.2e}")
    print(f"  First-order equivariance:   W_*={equiv_err_true:.2e}, W_*Q={equiv_err_ambig:.4f}")
    return dict(equiv_err_true=equiv_err_true, equiv_err_ambig=equiv_err_ambig)


def main():
    r1 = demo_within_representation()
    r2 = demo_symmetry_breaking()
    assert r1["e_geo_reduction_pct"] > 95.0
    assert r2["equiv_err_true"] < 1e-4 and r2["equiv_err_ambig"] > 0.5


if __name__ == "__main__":
    main()
