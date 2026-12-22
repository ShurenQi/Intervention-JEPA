"""Orthogonal relation fitting with feature and outcome objectives."""

import math
import torch
from torch import nn
from worldrep.data.controlled.protocol import RigidPrimitive
from worldrep.data.controlled.protocol import warp
from worldrep.methods.vision.objectives import relation_pairs
from worldrep.methods.vision.objectives import validate_region
from worldrep.methods.intervention import orthogonal_fit


class OperatorMoments:
    """Moment statistics for feature matching and endpoint outcome prediction."""

    def __init__(self, d, device):
        if isinstance(d, bool) or not isinstance(d, int) or d < 1:
            raise ValueError("Relation channel count must be a positive integer")
        self.c = torch.zeros(d, d, device=device, dtype=torch.float64)
        self.gram = torch.zeros(2, d, d, device=device, dtype=torch.float64)
        self.cross = torch.zeros(4, d, device=device, dtype=torch.float64)
        self.xsum = torch.zeros_like(self.cross)
        self.ysum = torch.zeros(4, device=device, dtype=torch.float64)
        self.ysq = torch.zeros_like(self.ysum)
        self.mass = torch.zeros_like(self.ysum)
        self.fit_constant = self.c.new_zeros(())
        self.ids = []

    def add(self, X, Y, target, valid, boxes, ids, *, anchor_X=None, anchor_valid=None):
        if (
            X.ndim != 3
            or min(X.shape) < 1
            or X.shape[-1] != self.c.shape[0]
            or Y.shape != X.shape
            or target.shape != (*X.shape[:2], 4)
            or boxes.shape != X.shape[:1]
            or len(ids) != len(X)
            or (anchor_X is not None and anchor_X.shape != X.shape)
        ):
            raise ValueError(
                "Moment tensors and original IDs must share the same batch/grid"
            )
        if len(set(ids)) != len(ids) or set(ids).intersection(self.ids):
            raise ValueError("Duplicate original")
        validate_region(valid, X.shape[:2])
        if anchor_valid is not None:
            validate_region(anchor_valid, X.shape[:2])
        if boxes.is_complex() or (
            boxes.dtype != torch.bool
            and torch.any(~torch.isfinite(boxes) | (boxes < 0))
        ):
            raise ValueError("Box availability weights must be finite and nonnegative")
        x, y, mask = X.double(), Y.double(), valid.double()
        weight = mask / mask.sum(1)[:, None]
        d = x.shape[-1]
        self.c.addmm_((y * weight[..., None]).reshape(-1, d).T, x.reshape(-1, d))
        self.fit_constant.add_(
            ((x.square().sum(-1) + y.square().sum(-1)) * weight).sum()
        )

        x = (X if anchor_X is None else anchor_X).double()
        mask = (valid if anchor_valid is None else anchor_valid).double()
        target = target.double()
        flat = x.reshape(-1, d)
        region = mask * boxes[:, None]
        columns = torch.stack((mask, mask, mask, region), -1)
        self.gram[0].addmm_(flat.T, (x * mask[..., None]).reshape(-1, d))
        self.gram[1].addmm_(flat.T, (x * region[..., None]).reshape(-1, d))
        self.cross.addmm_((target * columns).reshape(-1, 4).T, flat)
        self.xsum.addmm_(columns.reshape(-1, 4).T, flat)
        self.ysum.add_((target * columns).sum((0, 1)))
        self.ysq.add_((target.square() * columns).sum((0, 1)))
        self.mass.add_(columns.sum((0, 1)))
        self.ids.extend(ids)

    def finish(self):
        if not self.ids:
            raise ValueError("Empty TRAIN moments")
        return {
            k: getattr(self, k) / len(self.ids)
            for k in (
                "c",
                "gram",
                "cross",
                "xsum",
                "ysum",
                "ysq",
                "mass",
                "fit_constant",
            )
        }


def cost_and_gradient(R, coefficients, moments, fit_weight, anchor_weight):
    """Relation objective and ambient gradient on the orthogonal matrix family.

    The feature-fit expression uses R.T @ R = I. Its ambient gradient differs
    from the full quadratic by a normal component; the tangent gradient agrees.
    """
    W = coefficients[:-1].T.double()
    bias = coefficients[-1].double()
    B = W @ R
    G = moments["gram"][torch.tensor([0, 0, 0, 1], device=R.device)]
    BG = torch.einsum("jd,jde->je", B, G)
    C = moments["cross"] - bias[:, None] * moments["xsum"]
    T2 = moments["ysq"] - 2 * bias * moments["ysum"] + bias.square() * moments["mass"]
    fit = moments["fit_constant"] - 2 * (R * moments["c"]).sum()
    endpoint = (B * BG - 2 * B * C).sum() + T2.sum()
    total = fit_weight * fit + 0.5 * anchor_weight * endpoint
    gradient = -2 * fit_weight * moments["c"] + anchor_weight * W.T @ (BG - C)
    return (
        total,
        gradient,
        dict(
            fit1=float(fit),
            endpoint_anchor_SSE=float(endpoint),
            R_dependent_weighted_score=float(total),
        ),
    )


@torch.no_grad()
def refine_orthogonal(R, coefficients, moments, fit_weight, anchor_weight, steps=200):
    """Minimize the relation objective on O(d) by Cayley updates and backtracking."""
    if any(not math.isfinite(w) or w < 0 for w in (fit_weight, anchor_weight)):
        raise ValueError("Joint R weights must be finite and nonnegative")
    if not isinstance(steps, int) or steps < 0:
        raise ValueError("Joint R steps must be a nonnegative integer")
    R = R.double().clone()
    eye = torch.eye(len(R), device=R.device, dtype=R.dtype)
    if not torch.allclose(R.T @ R, eye, rtol=0, atol=1e-5):
        raise ValueError("Cayley initialization must be orthogonal")
    initial, grad, before = cost_and_gradient(
        R, coefficients, moments, fit_weight, anchor_weight
    )
    if not torch.isfinite(initial) or not torch.isfinite(grad).all():
        raise FloatingPointError("Nonfinite joint R objective")
    omega = grad @ R.T - R @ grad.T
    norm0 = float(omega.norm())
    history, completed = [before], 0
    for index in range(steps):
        value, grad, detail = cost_and_gradient(
            R, coefficients, moments, fit_weight, anchor_weight
        )
        omega = grad @ R.T - R @ grad.T
        norm = float(omega.norm())
        if norm < 1e-10:
            break
        eta, accepted = 0.5 / norm, False
        for attempt in range(32):
            candidate = torch.linalg.solve(
                eye + 0.5 * eta * omega, (eye - 0.5 * eta * omega) @ R
            )
            score, _, trial = cost_and_gradient(
                candidate, coefficients, moments, fit_weight, anchor_weight
            )
            if (
                torch.isfinite(score)
                and float(score) <= float(value) - 1e-4 * eta * 0.5 * norm**2
            ):
                R, accepted = candidate, True
                completed += 1
                break
            eta *= 0.5
        if not accepted:
            break
        if (index + 1) % 25 == 0 or index + 1 == steps:
            history.append(dict(step=index + 1, **trial))
    _, _, after = cost_and_gradient(R, coefficients, moments, fit_weight, anchor_weight)
    return R, dict(
        before=before,
        after=after,
        steps=completed,
        declared_steps=steps,
        initial_skew_gradient_norm=norm0,
        initial_Cayley_directional_derivative=-0.5 * norm0**2,
        final_orthogonality_max_error=float((R.T @ R - eye).abs().max()),
        history=history,
        constant_terms_omitted="fit0, nd0, and source endpoint of nd1 are independent of R",
        algorithm="Cayley minimization of feature and endpoint objectives with fixed encoder and outcome head",
    )


@torch.no_grad()
def collect_relation_moments(
    encoder,
    batches,
    patch_hw,
    *,
    quadrature="endpoint",
    micro_batch_size=16,
    bf16=False,
    device=None,
):
    """Collect per-intervention moments with the encoder frozen."""
    if micro_batch_size < 1:
        raise ValueError("Positive relation microbatch size required")
    mode, statistics = encoder.training, None
    flags = [(parameter, parameter.requires_grad) for parameter in encoder.parameters()]
    encoder.eval().requires_grad_(False)

    try:
        for cpu in batches:
            if cpu.split != "train":
                raise ValueError("Never estimate R on development/test images")
            for start in range(0, len(cpu.image_ids), micro_batch_size):
                b = cpu.select(slice(start, start + micro_batch_size))
                if device is not None:
                    b = b.to(device)
                with torch.autocast(
                    device_type=b.o0.device.type,
                    dtype=torch.bfloat16,
                    enabled=bf16 and b.o0.device.type == "cuda",
                ):
                    U0, Ug = encoder(b.o0), encoder(b.og)
                X, Y, valid = relation_pairs(
                    U0.float(), Ug.float(), b, patch_hw, quadrature
                )
                mapping = b.intervention_query.mapping
                anchor_X = warp(U0.float(), mapping, patch_hw)
                if statistics is None:
                    statistics = [
                        OperatorMoments(X.shape[-1], X.device) for _ in RigidPrimitive
                    ]
                for g in RigidPrimitive:
                    rows = torch.where(b.g == int(g))[0]
                    if len(rows):
                        statistics[int(g)].add(
                            X[rows],
                            Y[rows],
                            b.outcomeg[rows],
                            valid[rows],
                            b.boxes_available[rows],
                            [b.image_ids[i] for i in rows.cpu().tolist()],
                            anchor_X=anchor_X[rows],
                            anchor_valid=mapping.valid[rows],
                        )
        if statistics is None:
            raise ValueError("Empty calibration partition")
        return statistics
    finally:
        for parameter, enabled in flags:
            parameter.requires_grad_(enabled)
        encoder.train(mode)


@torch.no_grad()
def solve_joint_relations(
    statistics, head, weights, *, steps=32, previous=None, feature_seed=True
):
    """Fit orthogonal relations with the encoder and outcome head fixed.

    Per-instance moments define feature and endpoint objectives. The feature
    Procrustes estimate or previous relation initializes Cayley refinement."""
    layer = getattr(head, "readout", None)
    if (
        not isinstance(layer, nn.Linear)
        or layer.out_features != 4
        or layer.bias is None
    ):
        raise ValueError(
            "Joint relation fitting requires an affine readout with four outputs"
        )
    coefficients = torch.cat((layer.weight.T, layer.bias[None]), 0).detach().double()
    if not feature_seed and (previous is None or weights.fit1 != 0):
        raise ValueError(
            "Previous-only R refinement requires a previous R and zero fit1 weight"
        )
    matrices, reports = [], []
    for index, statistics_g in enumerate(statistics):
        moments = statistics_g.finish()
        if feature_seed:
            initial_matrix = orthogonal_fit(moments["c"])
        else:

            previous_matrix = previous[index].to(moments["c"])
            initial_matrix = orthogonal_fit(previous_matrix)

        if feature_seed and previous is not None and (weights.fit1 or weights.nd1):
            previous_matrix = previous[index].to(initial_matrix)

            previous_matrix = orthogonal_fit(previous_matrix)
            previous_cost, _, _ = cost_and_gradient(
                previous_matrix, coefficients, moments, weights.fit1, weights.nd1
            )
            initial_cost, _, _ = cost_and_gradient(
                initial_matrix, coefficients, moments, weights.fit1, weights.nd1
            )
            if previous_cost < initial_cost:
                initial_matrix = previous_matrix
        matrix, report = refine_orthogonal(
            initial_matrix, coefficients, moments, weights.fit1, weights.nd1, steps
        )
        matrix = matrix.float()
        matrices.append(matrix)
        reports.append(report)
    return (
        torch.stack(matrices),
        dict(
            optimizer="joint",
            partition="train",
            head="current training OutcomeHead; frozen for this R update; no refit",
            fit1_weight=weights.fit1,
            nd1_weight=weights.nd1,
            seed_policy=(
                "feature_procrustes_or_previous" if feature_seed else "previous_only"
            ),
            per_primitive=reports,
            stability_scope="The perturbation bound applies to the SVD initialization",
        ),
    )
