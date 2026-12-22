"""Existing image and text LeJEPA objectives."""

import math
import torch
from torch import nn
from worldrep.vendor import lejepa


class GlobalEppsPulley(lejepa.univariate.EppsPulley):
    """Epps-Pulley statistic over a global batch of independent instances."""

    def forward(self, x):
        xt = x.unsqueeze(-1) * self.t
        cosine, sine = xt.cos().mean(-3), xt.sin().mean(-3)
        return (
            ((cosine - self.phi).square() + sine.square()) @ self.weights * x.size(-2)
        )


class GlobalSlicing(lejepa.multivariate.SlicingUnivariateTest):
    """Sliced distribution test with update-indexed random projections."""

    def forward(self, x):
        with torch.no_grad():
            generator = self._get_generator(x.device, self.global_step.item())
            A = torch.randn(
                (x.size(-1), self.num_slices), device=x.device, generator=generator
            )
            A /= A.norm(p=2, dim=0)
            self.global_step.add_(1)
        return self.univariate_test(x @ A).mean()


class LeJEPALoss(nn.Module):
    """Global-view feature matching with a sliced Gaussianity regularizer."""

    def __init__(self, slices=1024, lamb=0.05, t_max=3.0, points=17):
        super().__init__()
        if not math.isfinite(lamb) or not 0 <= lamb <= 1:
            raise ValueError("LeJEPA mixture weight must be finite and in [0,1]")
        if isinstance(slices, bool) or not isinstance(slices, int) or slices < 1:
            raise ValueError("LeJEPA slice count must be a positive integer")
        if not math.isfinite(t_max) or t_max <= 0:
            raise ValueError("LeJEPA integration range must be finite and positive")
        if (
            isinstance(points, bool)
            or not isinstance(points, int)
            or points < 3
            or points % 2 != 1
        ):
            raise ValueError("LeJEPA integration requires an odd point count >= 3")
        self.lamb = lamb
        self.sigreg = GlobalSlicing(
            GlobalEppsPulley(t_max=t_max, n_points=points), num_slices=slices
        )

    def forward(self, z, n_global, step):
        if (
            z.ndim != 3
            or z.shape[1] < 2
            or z.shape[2] < 1
            or not 1 <= n_global <= z.shape[0]
        ):
            raise ValueError(
                "LeJEPA requires [views, distinct originals, projector channels]"
            )
        center = z[:n_global].mean(0)
        fit0 = (z - center).square().mean()
        self.sigreg.global_step.fill_(step)
        with torch.autocast(device_type=z.device.type, enabled=False):
            nd0 = self.sigreg(z.float())
        return (1 - self.lamb) * fit0 + self.lamb * nd0, dict(fit0=fit0, nd0=nd0)


def zero_order_loss(model, view_tokens, device):
    """Apply the PRH LeJEPA objective to two global and six local caption views."""
    if len(view_tokens) != 8:
        raise ValueError("The PRH objective requires two global and six local views")
    views = [x.to(device) for x in view_tokens]
    return model(global_views=views[:2], local_views=views[2:])
