"""Spatial action prediction from the current carrier and a two-dimensional pan action."""

import math

import torch
from torch import nn

from worldrep.data.controlled.protocol import State
from worldrep.data.controlled.protocol import centers
from worldrep.data.controlled.protocol import correspondence
from worldrep.data.controlled.protocol import warp


def _patch_hw(patch_hw):
    if (
        not isinstance(patch_hw, (tuple, list))
        or len(patch_hw) != 2
        or any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in patch_hw)
    ):
        raise ValueError("patch_hw must contain two integer dimensions >= 2")
    return tuple(patch_hw)


def _action(action):
    if (
        not isinstance(action, torch.Tensor)
        or not action.is_floating_point()
        or action.ndim != 2
        or action.shape[1] != 2
        or not len(action)
        or not torch.isfinite(action).all()
    ):
        raise ValueError("Action must be a nonempty finite floating [B,2] tensor")


def action_mapping(action, patch_hw=(14, 14)):
    """Map target coordinates q to source coordinates q + a.

    Actions use the current-view normalized coordinate system; the returned
    visibility mask defines scoring support.
    """
    _action(action)
    patch_hw = _patch_hw(patch_hw)
    with torch.no_grad():

        known = action.detach()
        if known.dtype in (torch.float16, torch.bfloat16):
            known = known.float()
        source = State.initial(
            torch.zeros_like(known),
            torch.eye(2, device=known.device, dtype=known.dtype).expand(
                len(known), 2, 2
            ),
        )
        return correspondence(source, source.act(known), patch_hw)


def pure_warp(source, action, patch_hw=(14, 14)):
    """Geometric action prediction by resampling the current carrier."""
    patch_hw = _patch_hw(patch_hw)
    _action(action)
    if (
        not isinstance(source, torch.Tensor)
        or not source.is_floating_point()
        or source.ndim != 3
        or source.shape[0] != len(action)
        or source.shape[1] != math.prod(patch_hw)
        or not source.shape[2]
        or source.device != action.device
        or not torch.isfinite(source).all()
    ):
        raise ValueError("Source must be finite [B,H*W,D] on the action device")
    return warp(source, action_mapping(action, patch_hw), patch_hw)


def _position(channels, patch_hw):

    q = centers(patch_hw, torch.empty((), dtype=torch.float32)).flatten(0, 1)
    frequency = torch.exp(
        torch.arange(channels // 4, dtype=torch.float32)
        * (-math.log(10000.0) / max(channels // 4 - 1, 1))
    )
    x, y = q[:, 0:1] * math.pi * frequency, q[:, 1:2] * math.pi * frequency
    return torch.cat((x.sin(), x.cos(), y.sin(), y.cos()), -1)[None]


class ActionPredictor(nn.Module):
    """Coordinate warp plus a two-block Transformer residual conditioned on action.

    The output projection starts at zero, so the initial prediction equals
    the geometric warp.
    """

    def __init__(self, channels=384, patch_hw=(14, 14), heads=6, depth=2, mlp_ratio=2):
        super().__init__()
        self.patch_hw = _patch_hw(patch_hw)
        if (
            isinstance(channels, bool)
            or not isinstance(channels, int)
            or channels < 4
            or channels % 4
            or not isinstance(heads, int)
            or heads < 1
            or channels % heads
            or not isinstance(depth, int)
            or depth < 1
            or not isinstance(mlp_ratio, int)
            or mlp_ratio < 1
        ):
            raise ValueError(
                "Require channels divisible by 4/heads and positive depth/mlp ratio"
            )
        self.channels, self.heads, self.depth, self.mlp_ratio = (
            channels,
            heads,
            depth,
            mlp_ratio,
        )
        self.input_projection = nn.Linear(channels, channels)
        self.action_embedding = nn.Sequential(
            nn.Linear(2, channels), nn.GELU(), nn.Linear(channels, channels)
        )
        self.register_buffer("position", _position(channels, self.patch_hw))
        block = nn.TransformerEncoderLayer(
            channels,
            heads,
            dim_feedforward=channels * mlp_ratio,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(block, depth, enable_nested_tensor=False)
        self.output_norm = nn.LayerNorm(channels)
        self.output_projection = nn.Linear(channels, channels)
        nn.init.zeros_(self.output_projection.weight)
        nn.init.zeros_(self.output_projection.bias)

    def architecture(self):
        return dict(
            channels=self.channels,
            patch_hw=list(self.patch_hw),
            heads=self.heads,
            depth=self.depth,
            mlp_ratio=self.mlp_ratio,
            interface="Phi(source, action); internally constructed q+a coordinate baseline",
            residual_input="complete source carrier + fixed positions + action; no padded warp tokens",
            initialization="zero residual",
            endpoint_or_mask_input=False,
        )

    def forward(self, source, action):
        if source.ndim != 3 or source.shape[-1] != self.channels:
            raise ValueError("Unexpected action-predictor carrier channels")
        baseline = pure_warp(source, action, self.patch_hw)

        value = self.input_projection(source)
        value = value + self.position.to(value)
        value = value + self.action_embedding(action.to(source.dtype))[:, None].to(
            value.dtype
        )
        residual = self.output_projection(self.output_norm(self.blocks(value)))
        return baseline + residual
