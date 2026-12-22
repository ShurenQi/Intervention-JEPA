"""Core first-order interventional learning primitives for Intervention JEPA.

Public API exported from :mod:`worldrep.methods.intervention`:
  - :func:`orthogonal_fit`: Closed-form shared orthogonal connection R_g (Prop. 3, Eq. 21).
  - :func:`orthogonal_relation`: Fit R_g directly from matched (source, target) rows.
  - :func:`polar_nearest_identity`: FP64 polar factor with identity-nearest nullspace completion.
  - :func:`transport`: Apply intervention connection Gamma_g U = R_g U S_g (Def. 5).
  - :func:`first_order_objective`: Compute L_fit^(1) and L_nd^(1) from a shared transported endpoint (Def. 6).
"""

from worldrep.methods.intervention import (
    first_order_objective,
    orthogonal_fit,
    orthogonal_relation,
    polar_nearest_identity,
    transport,
)

__all__ = [
    "orthogonal_fit",
    "orthogonal_relation",
    "polar_nearest_identity",
    "transport",
    "first_order_objective",
]
