"""LeJEPA vision encoder with global and spatial readouts."""

import hashlib
import json
import torch
from torch import nn
import torch.nn.functional as F
from worldrep.vendor.hf_src.model.image.vitv2.transformer import ViTv2
from worldrep.vendor.hf_src.layers.dino_head import DINOHead
from worldrep.vendor.hf_src.layers.attention import Attention
from worldrep.common.paths import local_path
from worldrep.data.controlled.protocol import linear_to_srgb


class SDPAAttention(Attention):
    """Scaled dot-product attention with pretrained query, key and value parameters."""

    def forward(self, x, return_attn=False):
        if return_attn:
            return super().forward(x, return_attn=True)
        b, n, c = x.shape
        q, k, v = (
            self.qkv(x)
            .reshape(b, n, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        result = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.proj_drop(self.proj(result.transpose(1, 2).reshape(b, n, c)))


class LeJEPAVisionEncoder(nn.Module):
    """Expose global LeJEPA projections and intermediate spatial carriers.

    The zero-order objective uses projected final CLS states. Intervention
    objectives use patch states at the configured carrier layer."""

    def __init__(
        self,
        *,
        channels=384,
        depth=12,
        heads=6,
        projector_hidden=2048,
        projector_dim=64,
        image_size=224,
        patch_size=16,
        sdpa=True,
        carrier_layer=None,
    ):
        super().__init__()
        self.backbone = ViTv2(
            img_size=image_size,
            patch_size=patch_size,
            embed_dim=channels,
            depth=depth,
            num_heads=heads,
            mlp_ratio=4,
            init_values=None,
            num_register_tokens=0,
            drop_path_rate=0.0,
        )
        self.backbone.cva_module_proj = DINOHead(
            in_dim=channels,
            hidden_dim=projector_hidden,
            bottleneck_dim=projector_dim,
            use_bn=False,
            use_last_layer=False,
        )
        self.channels = channels
        self.patch_hw = (image_size // patch_size,) * 2
        self.carrier_fp32 = True
        self.carrier_layer = depth if carrier_layer is None else carrier_layer
        if (
            not isinstance(self.carrier_layer, int)
            or not 1 <= self.carrier_layer <= depth
        ):
            raise ValueError("carrier_layer is a one-based transformer block index")
        self.register_buffer(
            "input_mean",
            torch.tensor([0.485, 0.456, 0.406])[None, :, None, None],
            persistent=False,
        )
        self.register_buffer(
            "input_std",
            torch.tensor([0.229, 0.224, 0.225])[None, :, None, None],
            persistent=False,
        )
        if sdpa:
            for block in self.backbone.blocks:
                block.attn.__class__ = SDPAAttention

    def tokens_srgb(self, image, *, layers=None):
        """Encode sRGB observations, optionally returning selected patch-state layers."""
        value = (image.float() - self.input_mean) / self.input_std
        tokens = self.backbone.prepare_tokens_with_masks(value)
        if layers is not None and (
            not layers
            or any(
                not isinstance(i, int) or not 1 <= i <= len(self.backbone.blocks)
                for i in layers
            )
        ):
            raise ValueError("Spatial layers must be valid one-based block indices")
        result = {}
        for index, block in enumerate(self.backbone.blocks, 1):
            tokens = block(tokens)
            if layers is not None and index in layers:
                result[index] = tokens[:, 1:].float()
            if layers is not None and index == max(layers):
                return result
        return tokens

    def zero_embeddings(self, image):
        """Project final normalized CLS states for the zero-order objective."""
        tokens = self.tokens_srgb(image)
        cls = self.backbone.norm(tokens[:, 0])
        return self.backbone.cva_module_proj(cls).float()

    def cls_embeddings(self, image):
        """Read final normalized CLS states without the LeJEPA projector."""
        tokens = self.tokens_srgb(image)
        return self.backbone.norm(tokens[:, 0]).float()

    def forward(self, world):
        """Read the configured patch carrier from normalized linear-RGB observations."""
        with torch.autocast(device_type=world.device.type, enabled=False):
            linear = world.float() * 0.25 + 0.5
            return self.tokens_srgb(
                linear_to_srgb(linear), layers=(self.carrier_layer,)
            )[self.carrier_layer]


def load_pretrained(cfg, device, *, sdpa=True):
    from safetensors.torch import load_file

    directory = local_path(cfg["pretrained"]["directory"])
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / manifest["file"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != manifest["sha256"] or path.stat().st_size != manifest["bytes"]:
        raise ValueError("LeJEPA checkpoint hash/size mismatch")
    architecture = manifest["architecture"]
    if (
        architecture["embed_dim"],
        architecture["depth"],
        architecture["num_heads"],
        architecture["patch_size"],
        architecture["num_register_tokens"],
        architecture["init_values"],
    ) != (384, 12, 6, 16, 0, None):
        raise ValueError(
            "Unsupported checkpoint architecture; do not silently remap parameters"
        )
    model = LeJEPAVisionEncoder(
        sdpa=sdpa, carrier_layer=cfg.get("relation", {}).get("carrier_layer")
    )
    state = load_file(str(path), device="cpu")

    model.load_state_dict(state, strict=True)
    return model.to(device), manifest


def image_views(model, views, selection, n_global, device):

    outputs = []
    for group in (views[:n_global], views[n_global:]):
        if group:
            image = torch.cat([v[selection] for v in group]).to(
                device, non_blocking=True
            )
            z = model.zero_embeddings(image)
            outputs.append(z.reshape(len(group), len(group[0][selection]), -1))
    return torch.cat(outputs, dim=0)
