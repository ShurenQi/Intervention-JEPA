"""Affine task probes and matched feature-path measurements."""

import math
import hashlib
import numpy as np
from PIL import Image
from worldrep.common.paths import local_path
from worldrep.experiments.internal.validity import (
    balanced_indices,
    fit_category,
    predict_category,
)

import torch


def _validate(source, truth, valid, boxes, ids):
    if source.ndim != 3 or truth.shape != (*source.shape[:2], 4):
        raise ValueError("Expected source [B,M,D] and truth [B,M,4]")
    if valid.shape != source.shape[:2] or boxes.shape != source.shape[:1]:
        raise ValueError("Expected valid [B,M] and annotated-original flags [B]")
    if not len(source) or not source.shape[1] or not source.shape[2]:
        raise ValueError("Empty original, patch or channel dimension")
    if len(ids) != len(source) or len(set(ids)) != len(ids):
        raise ValueError("Require unique original IDs in tensor row order")
    if not all(isinstance(identity, str) for identity in ids):
        raise ValueError("Original IDs must be strings")
    for value in (source, truth, valid, boxes):
        if not torch.isfinite(value).all():
            raise ValueError("Nonfinite diagnostic inputs")
    if torch.any((valid != 0) & (valid != 1)) or torch.any(valid.sum(1) == 0):
        raise ValueError("Require binary, nonempty common visibility per original")
    if torch.any((boxes != 0) & (boxes != 1)):
        raise ValueError("Boxes must flag genuine annotated originals")


def probe_moments(views, annotated, chunk_size=32):
    channels = views[0]["source"].shape[-1]
    outputs = 1 if annotated else 3
    G = torch.zeros(channels + 1, channels + 1, dtype=torch.float64)
    C = torch.zeros(channels + 1, outputs, dtype=torch.float64)
    constant = torch.zeros(outputs, dtype=torch.float64)
    selected = (
        views[0]["boxes"].bool().cpu()
        if annotated
        else torch.ones(len(views[0]["ids"]), dtype=torch.bool)
    )
    rows = selected.nonzero().flatten()
    if not len(rows):
        return None, None, None
    denominator = len(rows) * len(views)
    for view in views:
        for chunk in rows.split(chunk_size):
            U = view["source"][chunk].detach().double().cpu()
            Y = view["truth"][chunk].detach().double().cpu()
            Y = Y[..., 3:] if annotated else Y[..., :3]
            mask = view["valid"][chunk].detach().double().cpu()
            weight = mask / mask.sum(1, keepdim=True) / denominator
            X = torch.cat((U, torch.ones_like(U[..., :1])), -1)
            flat = X.reshape(-1, channels + 1)
            G.addmm_(flat.T, (X * weight[..., None]).reshape_as(flat))
            C.addmm_(flat.T, (Y * weight[..., None]).reshape(-1, outputs))
            constant += (Y * weight[..., None]).sum((0, 1))
    return G, C, constant


def solve_probe(G, C, ridge):
    regularized = G.clone()
    penalty = ridge * G[:-1, :-1].diag().mean()
    regularized.diagonal()[:-1].add_(penalty)

    if ridge == 0:
        return torch.linalg.lstsq(regularized, C, driver="gelsd").solution
    value, info = torch.linalg.solve_ex(regularized, C)
    if int(info) != 0:
        return torch.linalg.lstsq(regularized, C, driver="gelsd").solution
    return value


def _risk(prediction, truth, valid, boxes):
    mask = valid.detach().double().cpu()
    error = (
        prediction.detach().double().cpu() - truth.detach().double().cpu()
    ).square()
    denominator = mask.sum(1)
    rgb = (error[..., :3].mean(-1) * mask).sum(1) / denominator
    selected = boxes.bool().cpu()
    box = (error[selected, :, 3] * mask[selected]).sum(1) / denominator[selected]
    return rgb, box


def fit_probe(views, ridge):
    """Fit an affine probe on training source and primitive features.

    RGB uses every original; occupancy uses originals with box annotations."""
    if not views or not math.isfinite(ridge) or ridge < 0:
        raise ValueError("Require TRAIN views and a finite nonnegative ridge")
    first = views[0]
    for view in views:
        if view.get("split") != "train":
            raise ValueError("Probe fitting is TRAIN-only")
        if view.get("query_kind", "primitive") not in ("source", "primitive"):
            raise ValueError(
                "Only source and single-primitive endpoints may fit the probe"
            )
        _validate(
            view["source"], view["truth"], view["valid"], view["boxes"], view["ids"]
        )
        if list(view["ids"]) != list(first["ids"]):
            raise ValueError("Probe views must use identical ordered original IDs")
        if view["source"].shape[-1] != first["source"].shape[-1]:
            raise ValueError("Probe views must use the same carrier channels")
        if not torch.equal(view["boxes"].bool().cpu(), first["boxes"].bool().cpu()):
            raise ValueError("Annotation availability must agree across probe views")
    G, C, color_constant = probe_moments(views, False)
    coefficients = torch.zeros(first["source"].shape[-1] + 1, 4, dtype=torch.float64)
    coefficients[:, :3] = solve_probe(G, C, ridge)
    Gbox, Cbox, box_constant = probe_moments(views, True)
    if Gbox is not None:
        coefficients[:, 3:] = solve_probe(Gbox, Cbox, ridge)
    risks = []
    for view in views:
        rgb, box = _risk(
            view["source"].detach().double().cpu() @ coefficients[:-1]
            + coefficients[-1],
            view["truth"],
            view["valid"],
            view["boxes"],
        )
        risks.append(
            dict(
                RGB_MSE=float(rgb.mean()),
                box_MSE=float(box.mean()) if len(box) else None,
            )
        )
    metadata = dict(
        split="train",
        originals=len(first["ids"]),
        annotated_originals=int(first["boxes"].bool().sum()),
        views=len(views),
        channels=first["source"].shape[-1],
        RGB_valid_patch_observations=sum(int(view["valid"].sum()) for view in views),
        box_valid_patch_observations=sum(
            int(view["valid"][view["boxes"].bool()].sum()) for view in views
        ),
        weighting="equal original, equal view, equal valid patch within each view",
        ridge=ridge,
        bias_penalized=False,
        constant_TRAIN=color_constant.tolist()
        + [float(box_constant[0]) if box_constant is not None else None],
        fit_risk=dict(
            RGB_MSE=sum(row["RGB_MSE"] for row in risks) / len(risks),
            box_MSE=(
                (sum(row["box_MSE"] for row in risks) / len(risks))
                if Gbox is not None
                else None
            ),
            per_view=risks,
        ),
        interpretation="Affine readout fitted on training features.",
    )
    return coefficients.float(), metadata


@torch.no_grad()
def category_probe(model, train, dev, cfg, device):
    ntrain, ndev = (
        cfg["evaluation"]["category_train_per_class"],
        cfg["evaluation"]["category_dev_per_class"],
    )

    def extract(data, count, seed):
        chosen = balanced_indices(data, count, seed)
        values = []
        size = cfg["train"]["micro_batch_size"]
        for start in range(0, len(chosen), size):
            images = []
            for i in chosen[start : start + size]:
                with Image.open(local_path(data.records[i]["image"])) as opened:
                    image = opened.convert("RGB")
                    w, h = image.size
                    image = image.resize(
                        (round(w * 256 / min(w, h)), round(h * 256 / min(w, h))),
                        Image.Resampling.BICUBIC,
                    )
                    w, h = image.size
                    image = image.crop(
                        (
                            (w - 224) // 2,
                            (h - 224) // 2,
                            (w - 224) // 2 + 224,
                            (h - 224) // 2 + 224,
                        )
                    )
                    images.append(
                        torch.from_numpy(np.array(image, copy=True))
                        .permute(2, 0, 1)
                        .float()
                        / 255
                    )
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=cfg["train"]["bf16"] and device.type == "cuda",
            ):
                values.append(
                    model.cls_embeddings(torch.stack(images).to(device)).cpu()
                )
        identities = "\n".join((data.records[i]["id"] for i in chosen))
        return (
            torch.cat(values),
            torch.tensor([data.records[i]["label"] for i in chosen]),
            hashlib.sha256(identities.encode()).hexdigest(),
        )

    X, y, train_ids = extract(train, ntrain, cfg["seed"] + 1001)
    Z, target, dev_ids = extract(dev, ndev, cfg["seed"] + 1002)
    fitted = fit_category(X, y, 100, 0.001)
    correct = predict_category(Z, fitted) == target
    return dict(
        accuracy=float(correct.float().mean()),
        correct=correct.tolist(),
        train_originals=len(y),
        dev_originals=len(target),
        train_original_sha256=train_ids,
        dev_original_sha256=dev_ids,
        interface="Final normalized CLS representation.",
        scope="fixed small frozen affine probe, not full ImageNet100 linear evaluation",
    )
