import math
import numpy as np
import torch
from contextlib import nullcontext


def orthogonal_fit(cross, *, identity_completion=False, rcond=1e-10):
    if identity_completion:
        return polar_nearest_identity(cross, rcond)[0]
    left, _, right = torch.linalg.svd(cross)
    return left @ right


def transport(U, R, *, primitive_ids=None, spatial=None, fp32=False):
    if primitive_ids is not None and (
        U.ndim != 3
        or min(U.shape) < 1
        or R.ndim != 3
        or R.shape[0] < 1
        or R.shape[1:] != (U.shape[-1], U.shape[-1])
        or primitive_ids.shape != U.shape[:1]
        or primitive_ids.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError(
            "Require [B,M,D] carriers, [G,D,D] relations and B integer IDs"
        )
    context = (
        torch.autocast(device_type=U.device.type, enabled=False)
        if fp32
        else nullcontext()
    )
    with context:
        value = U.float() if fp32 and U.dtype in (torch.float16, torch.bfloat16) else U
        if primitive_ids is None:
            relation = R.detach().to(value) if fp32 else R.detach()
            transported = value @ relation.T
        else:
            matrices = R.detach().to(value).index_select(0, primitive_ids.to(U.device))
            transported = torch.bmm(value, matrices.transpose(1, 2))
    if spatial is not None:
        transported = spatial(transported)
    return transported


def first_order_objective(
    U0,
    Ug,
    R,
    q,
    *,
    feature_error,
    outcome_error,
    feature_args=(),
    source_outcome=(),
    target_outcome=(),
    joint_readout=False,
    primitive_ids=None,
    spatial=None,
    fp32=False,
):
    transported = transport(
        U0, R, primitive_ids=primitive_ids, spatial=spatial, fp32=fp32
    )
    fit1 = feature_error(transported, Ug, *feature_args)
    if joint_readout:
        predictions = q(torch.cat((U0, transported), dim=0))
        source, endpoint = predictions.chunk(2, dim=0)
        nd1 = 0.5 * (
            outcome_error(source, *source_outcome)
            + outcome_error(endpoint, *target_outcome)
        )
    else:
        nd1 = 0.5 * (
            outcome_error(q(U0), *source_outcome)
            + outcome_error(q(transported), *target_outcome)
        )
    return fit1, nd1


def orthogonal_relation(source, target):
    if source.ndim != 2 or source.shape != target.shape or len(source) < 2:
        raise ValueError("Need equally shaped matched representation rows")
    cross = target.detach().double().cpu().T @ source.detach().double().cpu()
    if not torch.isfinite(cross).all():
        raise FloatingPointError("Nonfinite relation fit")
    relation = orthogonal_fit(cross.numpy(), identity_completion=True)
    return torch.from_numpy(relation).float()


def polar_nearest_identity(cross, rcond=1e-10):
    relation, singular, rank, _ = _polar_identity_details(cross, rcond)
    return relation, singular, rank


def _as_matrix(value, *, name="array", allow_empty=False):
    if hasattr(value, "detach"):
        value = value.detach().cpu()

        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    result = np.asarray(value)
    if (
        result.ndim != 2
        or (not allow_empty and not result.shape[0])
        or not result.shape[1]
    ):
        raise ValueError(f"{name} must be a nonempty two-dimensional array")
    result = np.asarray(result, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains a nonfinite value")
    return result


def _polar_identity_details(cross, rcond):
    c = _as_matrix(cross, name="cross covariance")
    if c.shape[0] != c.shape[1]:
        raise ValueError(
            "Identity-nearest completion requires a square cross covariance"
        )
    if not math.isfinite(rcond) or not 0 <= rcond < 1:
        raise ValueError("rcond must be finite and lie in [0, 1)")
    width = c.shape[0]
    if not np.any(c):
        return (
            np.eye(width),
            np.zeros(width),
            0,
            {
                "unobserved_dimension": width,
                "completion_overlap_rank": width,
                "completion_tie_dimension": 0,
                "completion_unique": True,
            },
        )
    u, singular, vt = np.linalg.svd(c, full_matrices=True)
    v = vt.T
    rank = int((singular > singular[0] * rcond).sum())
    relation = u[:, :rank] @ v[:, :rank].T
    nullity = width - rank
    completion_rank = 0
    if nullity:
        u0, v0 = u[:, rank:], v[:, rank:]
        left, overlap, right = np.linalg.svd(u0.T @ v0, full_matrices=False)

        completion_rank = int((overlap > rcond * max(1.0, float(overlap[0]))).sum())
        relation += u0 @ (left @ right) @ v0.T
    return (
        relation,
        singular,
        rank,
        {
            "unobserved_dimension": nullity,
            "completion_overlap_rank": completion_rank,
            "completion_tie_dimension": nullity - completion_rank,
            "completion_unique": completion_rank == nullity,
        },
    )
