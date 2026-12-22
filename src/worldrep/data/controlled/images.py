"""Indexed sRGB images and exact image-space intervention transforms."""

from worldrep.common.paths import asset_root
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
import torch

from worldrep.common.io import sha256
from worldrep.data.controlled.protocol import linear_to_srgb, srgb_to_linear


def pixel_sha(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def center_view(image):
    w, h = image.size
    if min(w, h) < 1:
        raise ValueError("Empty indexed original")
    image = image.resize(
        (round(w * 256 / min(w, h)), round(h * 256 / min(w, h))),
        Image.Resampling.BICUBIC,
    )
    w, h = image.size
    image = image.crop(
        ((w - 224) // 2, (h - 224) // 2, (w - 224) // 2 + 224, (h - 224) // 2 + 224)
    )
    return torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255


class IndexedImages:
    def __init__(self, data_root):
        self.root = Path(data_root).resolve()
        self.index_path = asset_root() / "data/imagenet100/index.json"
        index = json.loads(self.index_path.read_text("utf-8"))
        self.index_sha256 = sha256(self.index_path)
        self.classes = index["classes"]
        if (
            not isinstance(self.classes, list)
            or not self.classes
            or len(self.classes) != len(set(self.classes))
            or any(not isinstance(c, str) or not c for c in self.classes)
        ):
            raise ValueError(
                "Require an ordered, unique class definition in the locked index"
            )
        self.records = index["records"]
        ids = [r["id"] for r in self.records]
        if len(ids) != len(set(ids)):
            raise ValueError("Index contains repeated original IDs")
        self.by_id = {r["id"]: r for r in self.records}
        for split in ("train", "dev"):
            labels = [r["label"] for r in self.records if r["split"] == split]
            if any(
                isinstance(label, bool) or not isinstance(label, int)
                for label in labels
            ) or set(labels) != set(range(len(self.classes))):
                raise ValueError(
                    "TRAIN and DEV must share exactly the indexed class definition"
                )

        train = {r["content_sha256"] for r in self.records if r["split"] == "train"}
        dev = {r["content_sha256"] for r in self.records if r["split"] == "dev"}
        if train & dev:
            raise ValueError("TRAIN and DEV decoded original content overlaps")

    def image(self, record):
        if (
            record["split"] not in ("train", "dev")
            or self.by_id.get(record["id"]) != record
        ):
            raise ValueError("Only unchanged indexed TRAIN/DEV records are enabled")
        logical = PurePosixPath(record["image"])
        if logical.is_absolute() or ".." in logical.parts or logical.parts[0] != "data":
            raise ValueError("Invalid indexed logical image path")
        path = self.root.joinpath(*logical.parts[1:])
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("Indexed image escaped datasets root")
        with Image.open(path) as opened:
            rgb = opened.convert("RGB")
            rgb.load()
            actual = pixel_sha(rgb)
            if actual != record["content_sha256"]:
                raise ValueError(
                    "Uncovered decoded RGB mismatch for "
                    + record["id"]
                    + "; expected="
                    + record["content_sha256"]
                    + "; actual="
                    + actual
                )
            return center_view(rgb)


def transform_srgb(source, word, protocol):
    """Apply D4 geometry and linear-RGB brightness or contrast to an sRGB image."""
    if source.ndim != 4 or source.shape[1] != 3 or source.shape[-2] != source.shape[-1]:
        raise ValueError("Require square native images [B,3,H,W]")
    if not torch.isfinite(source).all() or source.min() < 0 or source.max() > 1:
        raise ValueError("Require finite sRGB in [0,1]")
    spatial = source
    gain, bias = 1.0, 0.0
    for primitive in word:
        if primitive == 0:
            spatial = torch.rot90(spatial, 1, (-2, -1))
        elif primitive == 1:
            spatial = spatial.flip(-1)
        elif primitive == 2:
            gain, bias = protocol["beta"] * gain, protocol["beta"] * bias
        elif primitive == 3:
            gain, bias = (
                protocol["gamma"] * gain,
                protocol["gamma"] * bias + (1 - protocol["gamma"]) * protocol["mu0"],
            )
        else:
            raise ValueError("Unknown primitive")
    if gain == 1.0 and bias == 0.0:
        return spatial.contiguous()
    linear = srgb_to_linear(spatial) * gain + bias
    return linear_to_srgb(linear).contiguous()


def to_world(srgb):
    """Convert sRGB observations to the normalized linear-RGB state coordinates."""
    return (srgb_to_linear(srgb) - 0.5) / 0.25
