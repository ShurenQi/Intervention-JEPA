"""Endpoint matching, outcome anchoring and relation transport."""

from dataclasses import dataclass
import math
import torch
from torch import Tensor
from worldrep.data.controlled.protocol import warp


@dataclass(frozen=True)
class LossWeights:
    nd0: float
    fit1: float
    nd1: float

    def __post_init__(self):
        if any(not math.isfinite(w) or w < 0 for w in (self.nd0, self.fit1, self.nd1)):
            raise ValueError("Loss weights must be finite and nonnegative")


def validate_region(valid: Tensor, shape):
    """Require finite nonnegative visibility weights and a nonempty region per original."""
    if valid.shape != shape or valid.is_complex():
        raise ValueError("Visibility weights must match the original/patch grid")
    if valid.dtype != torch.bool and torch.any(~torch.isfinite(valid) | (valid < 0)):
        raise ValueError("Visibility weights must be finite and nonnegative")
    mass = valid.sum(1)
    if torch.any((mass <= 0) | ~torch.isfinite(mass)):
        raise ValueError("Reject sample with zero or nonfinite visible patch mass")


def _patch_errors(prediction: Tensor, target: Tensor, valid: Tensor):
    if (
        prediction.ndim != 3
        or min(prediction.shape) < 1
        or prediction.shape != target.shape
    ):
        raise ValueError("Prediction, target, and common spatial region must agree")
    validate_region(valid, prediction.shape[:2])
    return (prediction.float() - target.float()).square() * valid[..., None]


def patch_sse(prediction: Tensor, target: Tensor, valid: Tensor):
    """Squared relation error, normalized by visible patches within each instance."""
    return (_patch_errors(prediction, target, valid).sum((1, 2)) / valid.sum(1)).mean()


def outcome_sse(
    prediction: Tensor, target: Tensor, valid: Tensor, boxes_available: Tensor | None
):
    """Squared outcome error, summed over patches and averaged over instances.

    Linear RGB is observed for every instance. Occupancy contributes only
    where object-box annotations are available.
    """
    error = _patch_errors(prediction, target, valid)
    if prediction.shape[-1] != 4:
        raise ValueError("Outcome prediction requires RGB and occupancy channels")
    if boxes_available is not None:
        if (
            boxes_available.shape != prediction.shape[:1]
            or boxes_available.is_complex()
        ):
            raise ValueError("Box availability must contain one weight per original")
        if boxes_available.dtype != torch.bool and torch.any(
            ~torch.isfinite(boxes_available) | (boxes_available < 0)
        ):
            raise ValueError("Box availability weights must be finite and nonnegative")
        coordinates = error.new_ones(len(error), 1, error.shape[-1])
        coordinates[..., 3] = boxes_available.to(error)[:, None]
        error = error * coordinates
    return error.sum((1, 2)).mean()


def relation_pairs(U0, Ug, batch, patch_hw, quadrature="source"):
    """Match physical locations for relation fitting and calibration."""
    if quadrature == "source":
        return U0, warp(Ug, batch.pullback, patch_hw), batch.pullback.valid
    if quadrature == "endpoint":
        mapping = batch.intervention_query.mapping
        return warp(U0, mapping, patch_hw), Ug, mapping.valid
    raise ValueError("Relation quadrature must be source or endpoint")
