"""Controlled states, image rendering and geometric correspondences.

Images use linear RGB. Geometry uses (x, y) in [-1, 1] with
align_corners=False. Training draws independent per-image primitives.
Counterfactual actions lie in the intersection of the original and
transported action supports.
"""

from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Sequence
import torch
from torch import Tensor
import torch.nn.functional as nnf


SAMPLING_VERSION = "independent-start-action-v1"


class RigidPrimitive(IntEnum):
    """Primitive identifiers for rotation, reflection, brightness and contrast."""

    ROT = 0
    MIRROR = 1
    BRIGHTNESS = 2
    CONTRAST = 3


@dataclass(frozen=True)
class RigidProtocol:
    """Parameters for rotation, reflection, brightness and contrast interventions."""

    beta: float
    gamma: float
    mu0: float
    action_radius: float
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    image_hw: tuple[int, int] = (224, 224)
    patch_size: int = 16

    def __post_init__(self):
        if min(self.beta, self.gamma, self.action_radius) <= 0:
            raise ValueError("Intervention gains and action radius must be positive")
        if any(v == 1 for v in (self.beta, self.gamma)):
            raise ValueError("Controlled primitives must be nonidentity")
        if not 0 <= self.mu0 <= 1 or min(self.std) <= 0:
            raise ValueError("Invalid reference gray or normalization")
        if min(self.image_hw) < self.patch_size * 2:
            raise ValueError("At least two patch centers per axis are required")
        if any(v % self.patch_size for v in self.image_hw):
            raise ValueError("Image dimensions must be divisible by patch size")
        if self.image_hw[0] != self.image_hw[1]:
            raise ValueError(
                "Rotation-mirror grid protocol requires square observations"
            )

    @property
    def patch_hw(self):
        return tuple(v // self.patch_size for v in self.image_hw)

    @property
    def primitives(self):
        return RigidPrimitive

    def validate_primitive(self, g):
        ids = torch.as_tensor(g)
        if torch.any((ids < 0) | (ids >= len(RigidPrimitive))):
            raise ValueError("Require ROT, MIRROR, BRIGHTNESS or CONTRAST")

    def operator(self, g, like: Tensor):
        self.validate_primitive(g)
        ids = torch.as_tensor(g, device=like.device, dtype=torch.long)
        if ids.ndim == 0:
            ids = ids.expand(len(like))
        if ids.shape != (len(like),) or torch.any((ids < 0) | (ids > 3)):
            raise ValueError("Provide one of the four primitive IDs per image")
        G = (
            torch.eye(2, device=like.device, dtype=like.dtype)
            .expand(len(like), 2, 2)
            .clone()
        )
        gain, bias = like.new_ones(len(like), 1), like.new_zeros(len(like), 1)
        G[ids == RigidPrimitive.ROT] = like.new_tensor([[0.0, -1.0], [1.0, 0.0]])
        G[ids == RigidPrimitive.MIRROR] = like.new_tensor([[-1.0, 0.0], [0.0, 1.0]])
        gain[ids == RigidPrimitive.BRIGHTNESS] = self.beta
        gain[ids == RigidPrimitive.CONTRAST] = self.gamma
        bias[ids == RigidPrimitive.CONTRAST] = (1 - self.gamma) * self.mu0
        return G, gain, bias


@dataclass(frozen=True)
class State:
    c: Tensor
    frame: Tensor
    gain: Tensor
    bias: Tensor

    @classmethod
    def initial(cls, c: Tensor, frame: Tensor):
        if c.ndim != 2 or c.shape[1] != 2 or frame.shape != (len(c), 2, 2):
            raise ValueError("Expected c=[B,2], frame=[B,2,2]")
        return cls(c, frame, c.new_ones(len(c), 1), c.new_zeros(len(c), 1))

    def act(self, a: Tensor):
        if a.shape != self.c.shape:
            raise ValueError("Action must be [B,2] in CURRENT view coordinates")
        return replace(self, c=self.c + (self.frame @ a[..., None]).squeeze(-1))

    def intervene(self, g: RigidPrimitive | Tensor, p: RigidProtocol):
        G, k, b = p.operator(g, self.c)

        return replace(
            self, frame=self.frame @ G, gain=k * self.gain, bias=k * self.bias + b
        )


def apply_word(s: State, word: Sequence[RigidPrimitive], p: RigidProtocol):
    for g in word:
        s = s.intervene(g, p)
    return s


def _validate_action_support(a: Tensor, p: RigidProtocol):
    if a.ndim != 2 or a.shape[1] != 2 or not torch.isfinite(a).all():
        raise ValueError("Actions must be finite [B,2] tensors")
    if torch.any(a.abs() > p.action_radius + 1e-7):
        raise ValueError("Action must lie in the trained action support")


def sample_actions(
    n: int, p: RigidProtocol, like: Tensor, *, generator: torch.Generator | None = None
):
    """Sample training actions independently of the intervention."""
    return (
        torch.rand(n, 2, device=like.device, dtype=like.dtype, generator=generator) * 2
        - 1
    ) * p.action_radius


def transport_action(a: Tensor, g: RigidPrimitive | Tensor, p: RigidProtocol):
    """Transport an action in the counterfactual query support."""
    _validate_action_support(a, p)
    G, _, _ = p.operator(g, a)
    ag = torch.linalg.solve(G, a[..., None]).squeeze(-1)
    if not torch.isfinite(ag).all() or torch.any(ag.abs() > p.action_radius + 1e-7):
        raise ValueError("a and a^g must both lie in the trained action support")
    return ag


def centers(hw: tuple[int, int], like: Tensor):
    h, w = hw
    y = (torch.arange(h, device=like.device, dtype=like.dtype) + 0.5) * (2 / h) - 1
    x = (torch.arange(w, device=like.device, dtype=like.dtype) + 0.5) * (2 / w) - 1
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack((xx, yy), -1)


def world_points(s: State, q: Tensor):
    return torch.einsum("bij,hwj->bhwi", s.frame, q) + s.c[:, None, None, :]


@dataclass(frozen=True)
class SamplingMap:
    grid: Tensor
    valid: Tensor

    def to(self, device, non_blocking=False):
        return SamplingMap(
            self.grid.to(device, non_blocking=non_blocking),
            self.valid.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self):
        return SamplingMap(self.grid.pin_memory(), self.valid.pin_memory())


def correspondence(
    source: State, target: State, hw: tuple[int, int], path: Sequence[State] = ()
):
    """Construct direct geometric correspondence and common visibility."""
    q = centers(hw, source.c)
    points = world_points(target, q)
    delta = (points - source.c[:, None, None, :]).flatten(1, 2)
    grid = torch.linalg.solve(source.frame, delta.transpose(1, 2)).transpose(1, 2)
    grid = grid.reshape(len(source.c), *hw, 2)

    bound = source.c.new_tensor([1 - 1 / hw[1], 1 - 1 / hw[0]])
    valid = (grid.abs() <= bound + 1e-6).all(-1)

    offsets = source.c.new_tensor(
        [
            [-1 / hw[1], -1 / hw[0]],
            [1 / hw[1], -1 / hw[0]],
            [-1 / hw[1], 1 / hw[0]],
            [1 / hw[1], 1 / hw[0]],
        ]
    )
    corners = (
        points[..., None, :]
        + torch.einsum("bij,kj->bki", target.frame, offsets)[:, None, None]
    )
    for s in (source, target, *path):
        d = (corners - s.c[:, None, None, None, :]).reshape(len(s.c), -1, 2)
        local = torch.linalg.solve(s.frame, d.transpose(1, 2)).transpose(1, 2)
        ok = (local.abs() <= 1 + 1e-6).all(-1).reshape(len(s.c), *hw, 4).all(-1)
        valid = valid & ok
    valid = valid.flatten(1)
    if torch.any(valid.sum(1) == 0):
        raise ValueError("Reject query: no complete common patch")
    return SamplingMap(grid, valid)


class _FixedGeometryBilinear(torch.autograd.Function):
    """Bilinear resampling with the transpose interpolation operator as its adjoint."""

    @staticmethod
    def forward(ctx, spatial, grid):
        ctx.source_hw = spatial.shape[-2:]
        ctx.save_for_backward(grid)
        return nnf.grid_sample(
            spatial, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )

    @staticmethod
    def backward(ctx, grad_output):
        (grid,) = ctx.saved_tensors
        h, w = ctx.source_hw
        b = len(grid)
        with torch.autocast(device_type=grid.device.type, enabled=False):
            xy = grid.reshape(b, -1, 2)
            x = ((xy[..., 0] + 1) * w - 1) / 2
            y = ((xy[..., 1] + 1) * h - 1) / 2
            x0, y0 = torch.floor(x), torch.floor(y)
            dx, dy = x - x0, y - y0
            matrix = grid.new_zeros(b, xy.shape[1], h * w)
            for ix, iy, coefficient in (
                (x0, y0, (1 - dx) * (1 - dy)),
                (x0 + 1, y0, dx * (1 - dy)),
                (x0, y0 + 1, (1 - dx) * dy),
                (x0 + 1, y0 + 1, dx * dy),
            ):
                inside = (ix >= 0) & (ix < w) & (iy >= 0) & (iy < h)
                index = iy.clamp(0, h - 1).long() * w + ix.clamp(0, w - 1).long()

                matrix.scatter_add_(
                    2, index[..., None], (coefficient * inside)[..., None]
                )
            outgoing = grad_output.flatten(2).transpose(1, 2)
            incoming = torch.bmm(matrix.transpose(1, 2), outgoing)
            return incoming.transpose(1, 2).reshape(b, grad_output.shape[1], h, w), None


def warp(U: Tensor, mapping: SamplingMap, source_hw: tuple[int, int]):
    b, m, d = U.shape
    if m != source_hw[0] * source_hw[1]:
        raise ValueError("Patch count does not match source grid")
    spatial = U.transpose(1, 2).reshape(b, d, *source_hw)

    with torch.autocast(device_type=U.device.type, enabled=False):
        if spatial.dtype in (torch.float16, torch.bfloat16):
            spatial = spatial.float()
        grid = mapping.grid.to(spatial)
        if grid.requires_grad:
            raise ValueError("Transport geometry is known, not a learnable target")
        sampled = _FixedGeometryBilinear.apply(spatial, grid)
    return sampled.flatten(2).transpose(1, 2)


@dataclass(frozen=True)
class PredictionQuery:
    condition: Tensor
    mapping: SamplingMap

    def to(self, device, non_blocking=False):
        return PredictionQuery(
            self.condition.to(device, non_blocking=non_blocking),
            self.mapping.to(device, non_blocking=non_blocking),
        )

    def pin_memory(self):
        return PredictionQuery(self.condition.pin_memory(), self.mapping.pin_memory())

    def shuffled(self, permutation: Tensor):

        return PredictionQuery(
            self.condition[permutation],
            SamplingMap(
                self.mapping.grid[permutation], self.mapping.valid[permutation]
            ),
        )


def srgb_to_linear(value: Tensor):
    """Convert sRGB channel values to linear-light RGB."""
    return torch.where(
        value <= 0.04045, value / 12.92, ((value + 0.055) / 1.055).pow(2.4)
    )


def linear_to_srgb(value: Tensor):
    """Convert linear-light RGB to sRGB with a finite inactive-branch derivative."""
    high = 1.055 * value.clamp_min(1e-12).pow(1 / 2.4) - 0.055
    return torch.where(value <= 0.0031308, 12.92 * value, high)


def render(image: Tensor, s: State, p: RigidProtocol, boxes: Tensor):
    """Render an observation and patch outcomes from the source image.

    Outcomes are mean linear RGB and box occupancy. Boxes have shape
    [B, N, 4] with normalized source-image XYXY coordinates.
    """
    if image.ndim != 4 or image.shape[1] != 3 or len(image) != len(s.c):
        raise ValueError("Expected a shared linear-RGB image [B,3,H,W]")
    if boxes.ndim != 3 or boxes.shape[0] != len(image) or boxes.shape[-1] != 4:
        raise ValueError("Provide localization boxes [B,N,4]")
    q = centers(p.image_hw, s.c)
    points = world_points(s, q).to(image)
    bound = image.new_tensor([1 - 1 / image.shape[-1], 1 - 1 / image.shape[-2]])
    if torch.any(points.abs() > bound + 1e-6):
        raise ValueError("Reject state: rendering requires unknown original pixels")
    rgb = nnf.grid_sample(
        image, points, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    rgb = s.gain.to(rgb)[..., None, None] * rgb + s.bias.to(rgb)[..., None, None]
    if (
        not torch.isfinite(rgb).all()
        or torch.any(rgb < -1e-6)
        or torch.any(rgb > 1 + 1e-6)
    ):
        raise ValueError(
            "Reject photometry: choose strengths/path lengths within gamut"
        )
    lo, hi = boxes[..., :2].to(points), boxes[..., 2:].to(points)
    inside = (
        (points[..., None, :] >= lo[:, None, None])
        & (points[..., None, :] <= hi[:, None, None])
    ).all(-1)
    nonempty = (hi > lo).all(-1)[:, None, None]
    region = (inside & nonempty).any(-1).to(rgb.dtype)[:, None]
    outcomes = torch.cat((rgb, region), 1)
    outcomes = (
        nnf.avg_pool2d(outcomes, p.patch_size, p.patch_size).flatten(2).transpose(1, 2)
    )
    mean = rgb.new_tensor(p.mean)[None, :, None, None]
    std = rgb.new_tensor(p.std)[None, :, None, None]
    return (rgb - mean) / std, outcomes


@dataclass(frozen=True)
class ControlledBatch:
    o0: Tensor
    oa: Tensor
    og: Tensor
    outcome0: Tensor
    outcomeg: Tensor
    action_query: PredictionQuery
    intervention_query: PredictionQuery
    pullback: SamplingMap
    g: Tensor
    image_ids: tuple[str, ...]
    split: str
    boxes_available: Tensor | None = None

    def select(self, selection):
        """Select rows from a previously rendered batch."""
        ids = tuple(self.image_ids[i] for i in range(len(self.image_ids))[selection])

        def query(q):
            return PredictionQuery(
                q.condition[selection],
                SamplingMap(q.mapping.grid[selection], q.mapping.valid[selection]),
            )

        return replace(
            self,
            **{
                name: getattr(self, name)[selection]
                for name in ("o0", "oa", "og", "outcome0", "outcomeg", "g")
            },
            action_query=query(self.action_query),
            intervention_query=query(self.intervention_query),
            pullback=SamplingMap(
                self.pullback.grid[selection], self.pullback.valid[selection]
            ),
            image_ids=ids,
            boxes_available=(
                None
                if self.boxes_available is None
                else self.boxes_available[selection]
            ),
        )

    def to(self, device, non_blocking=False):
        return replace(
            self,
            **{
                name: getattr(self, name).to(device, non_blocking=non_blocking)
                for name in (
                    "o0",
                    "oa",
                    "og",
                    "outcome0",
                    "outcomeg",
                    "action_query",
                    "intervention_query",
                    "pullback",
                    "g",
                )
            },
            boxes_available=(
                None
                if self.boxes_available is None
                else self.boxes_available.to(device, non_blocking=non_blocking)
            ),
        )

    def pin_memory(self):
        return replace(
            self,
            **{
                name: getattr(self, name).pin_memory()
                for name in (
                    "o0",
                    "oa",
                    "og",
                    "outcome0",
                    "outcomeg",
                    "action_query",
                    "intervention_query",
                    "pullback",
                    "g",
                )
            },
            boxes_available=(
                None
                if self.boxes_available is None
                else self.boxes_available.pin_memory()
            ),
        )


def make_batch(
    image: Tensor,
    s: State,
    a: Tensor,
    g: Tensor,
    p: RigidProtocol,
    boxes: Tensor,
    image_ids: tuple[str, ...],
    split: str = "train",
    require_object_visibility: bool = False,
    *,
    source_render=None,
    action_render=None,
):
    """Render matched source, intervention and action endpoints from one image.

    Training uses single-primitive interventions.
    """
    g = torch.as_tensor(g, device=s.c.device, dtype=torch.long)
    if g.shape != (len(image),):
        raise ValueError(
            "Sample a primitive ID per original image; use mixed training batches"
        )
    if len(image_ids) != len(image) or len(set(image_ids)) != len(image_ids):
        raise ValueError("Each batch must contain distinct original image IDs")

    _validate_action_support(a, p)
    sa, sg = s.act(a), s.intervene(g, p)
    o0, y0 = render(image, s, p, boxes) if source_render is None else source_render
    oa, _ = render(image, sa, p, boxes) if action_render is None else action_render
    og, yg = render(image, sg, p, boxes)
    forward = correspondence(s, sg, p.patch_hw)
    backward = correspondence(sg, s, p.patch_hw)
    action_map = correspondence(s, sa, p.patch_hw)

    available = (boxes[..., 2:] > boxes[..., :2]).all(-1).any(-1)
    visible0 = (y0[..., 3] * backward.valid).sum(1) > 0
    visibleg = (yg[..., 3] * forward.valid).sum(1) > 0
    if require_object_visibility and torch.any(available & (~visible0 | ~visibleg)):
        raise ValueError("Reject query: annotated object absent from common area")
    G, gain, bias = p.operator(g, a)
    desc = torch.cat((G.flatten(1), gain, bias), 1)
    return ControlledBatch(
        o0,
        oa,
        og,
        y0,
        yg,
        PredictionQuery(a, action_map),
        PredictionQuery(desc, forward),
        backward,
        g,
        image_ids,
        split,
        available,
    )
