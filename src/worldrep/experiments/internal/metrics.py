"""Feature measurements, outcome probes and confidence intervals."""

import torch
from worldrep.models.readouts import OutcomeHead


def paired_interval(values, repetitions, confidence, seed):
    """Bootstrap paired measurements over independent originals."""
    values = values.detach().double().cpu().flatten()
    if len(values) < 2 or repetitions < 100 or not 0.5 < confidence < 1:
        raise ValueError("Need distinct query originals and a valid bootstrap protocol")
    generator = torch.Generator().manual_seed(seed)
    estimates = []
    for start in range(0, repetitions, 100):
        ids = torch.randint(
            len(values),
            (min(100, repetitions - start), len(values)),
            generator=generator,
        )
        estimates.append(values[ids].mean(1))
    estimates = torch.cat(estimates)
    alpha = (1 - confidence) / 2
    return dict(
        mean=float(values.mean()),
        lower=float(estimates.quantile(alpha)),
        upper=float(estimates.quantile(1 - alpha)),
        confidence=confidence,
        bootstrap_unit="original",
        repetitions=repetitions,
    )


def per_original_risk(prediction, target, valid):
    if (
        prediction.shape != target.shape
        or prediction.shape[:2] != valid.shape
        or torch.any(valid.sum(1) == 0)
    ):
        raise ValueError(
            "Risk requires the same state carrier and nonempty common regions"
        )
    return ((prediction.float() - target.float()).square() * valid[..., None]).sum(
        (1, 2)
    ) / valid.sum(1)


def per_original_rgb(prediction, target, valid):
    return per_original_risk(prediction[..., :3], target[..., :3], valid) / 3


def target_variance(Y, valid):

    weight = valid.float() / valid.sum(1)[:, None]
    mass = weight.sum(0)
    center = (Y * weight[..., None]).sum(0) / mass.clamp_min(1e-12)[:, None]
    return float(per_original_risk(Y, center[None].expand_as(Y), valid).mean())


def orthogonal_norm_lower_bound(source, target, valid):
    """Compute the reverse-triangle bound for orthogonal feature transport."""
    if (
        source.shape != target.shape
        or source.shape[:2] != valid.shape
        or torch.any(valid.sum(1) == 0)
    ):
        raise ValueError(
            "Norm bound requires the same carrier and nonempty common regions"
        )
    gap = (source.float().norm(dim=-1) - target.float().norm(dim=-1)).square()
    return (gap * valid).sum(1) / valid.sum(1)


def carrier_channel_spectrum(U, valid):
    """Measure channel covariance after centering each spatial position."""
    if U.shape[:2] != valid.shape or torch.any(valid.sum(1) == 0):
        raise ValueError("Spectrum requires nonempty common regions")
    value = U.detach().double()
    weight = valid.double() / valid.sum(1)[:, None]
    mass = weight.sum(0)
    center = (value * weight[..., None]).sum(0) / mass.clamp_min(1e-12)[:, None]
    delta = value - center[None]
    flat = delta.reshape(-1, U.shape[-1])
    weighted = (delta * weight[..., None]).reshape_as(flat)
    covariance = weighted.T @ flat / len(U)
    eigen = torch.linalg.eigvalsh(covariance).clamp_min(0)
    trace = eigen.sum()
    probability = eigen / trace.clamp_min(1e-30)
    positive = probability[probability > 0]
    return dict(
        centered_per_position=True,
        independent_originals=len(U),
        channels=U.shape[-1],
        trace=float(trace),
        top1_variance_fraction=float(eigen[-1] / trace.clamp_min(1e-30)),
        effective_rank=(
            float(torch.exp(-(positive * positive.log()).sum()))
            if len(positive)
            else 0.0
        ),
        lambda_min=float(eigen[0]),
        lambda_max=float(eigen[-1]),
        relative_lambda_min=float(eigen[0] / eigen[-1].clamp_min(1e-30)),
        numerical_rank_at_1e_minus6=int((eigen > eigen[-1] * 1e-6).sum()),
        interpretation="Empirical channel covariance and numerical-rank measurements.",
    )


def choose_indices(dataset, n, seed):
    return torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed))[
        :n
    ].tolist()


def readout(source, truth, boxes, ridge):

    U, Y = source[boxes].double(), truth[boxes].double()
    if not len(U):
        raise ValueError("Annotated TRAIN originals required")
    X = torch.cat((U, torch.ones_like(U[..., :1])), -1)
    G = torch.einsum("bmd,bme->de", X, X) / (len(X) * X.shape[1])
    C = torch.einsum("bmd,bme->de", X, Y) / (len(X) * X.shape[1])
    penalty = ridge * G[:-1, :-1].diag().mean()
    G += torch.diag(
        torch.cat((torch.full_like(G.diag()[:-1], penalty), G.new_zeros(1)))
    )
    return torch.linalg.solve(G, C).float()


def head_from_coefficients(coefficients, device):
    head = OutcomeHead(len(coefficients) - 1).to(device)
    with torch.no_grad():
        head.readout.weight.copy_(coefficients[:-1].T)
        head.readout.bias.copy_(coefficients[-1])
    return head


def weighted_feature_gram(X, valid, chunk_size=32):
    """Compute feature covariance with equal weight per original."""
    if torch.any(valid.sum(1) == 0):
        raise ValueError("Empty visible original in feature Gram")
    d = X.shape[-1]
    G = torch.zeros(d, d, dtype=torch.float64, device=X.device)
    for start in range(0, len(X), chunk_size):
        x = X[start : start + chunk_size].double()
        mask = valid[start : start + chunk_size].double()
        w = mask / mask.sum(1, keepdim=True)
        G.addmm_(
            x.reshape(-1, d).T, (x * w[..., None]).reshape(-1, d), alpha=1 / len(X)
        )
    return G


def occupancy_mse(pred, truth, valid, boxes):
    rows = boxes.bool()
    if not rows.any():
        return None
    error = (pred[rows, :, 3] - truth[rows, :, 3]).square()
    return float(((error * valid[rows]).sum(1) / valid[rows].sum(1)).mean())


def content_check(train, dev, layer, matrices):
    x = dev["aligned"][layer] - train["aligned"][layer].mean(0)
    y = dev["target"][layer] - train["target"][layer].mean(0)
    valid = dev["valid"]
    base = per_original_risk(x, y, valid)
    result = {}
    for name, R in matrices.items():
        pred = x @ R.T
        risk = per_original_risk(pred, y, valid)
        shuffled = per_original_risk(pred, y.roll(1, 0), valid)
        result[name] = dict(
            content_feature_SSE=float(risk.mean()),
            content_gain_over_coordinate_percent=100
            * float((base.mean() - risk.mean()) / base.mean()),
            matched_over_shuffled=float(risk.mean() / shuffled.mean()),
            shuffled_minus_matched_CI95=paired_interval(
                shuffled - risk, 1000, 0.95, 409
            ),
        )
    return result
