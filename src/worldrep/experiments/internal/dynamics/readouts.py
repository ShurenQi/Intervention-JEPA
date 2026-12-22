"""Fixed training probes for action prediction and localization."""

import copy
import hashlib
from pathlib import Path

from PIL import Image, ImageDraw
import torch
from torch import nn

from worldrep.experiments.internal.metrics import choose_indices
from worldrep.experiments.internal.metrics import carrier_channel_spectrum
from worldrep.data.controlled.actions import build_action_sample
from worldrep.data.controlled.actions import display_rgb
from worldrep.experiments.internal.representation.metrics import fit_probe
from worldrep.experiments.internal.representation.metrics import probe_moments
from worldrep.experiments.internal.representation.metrics import solve_probe
from worldrep.data.controlled.protocol import RigidPrimitive as P
from worldrep.experiments.internal.representation.evaluation import extract
from worldrep.experiments.internal.representation.identity import tensor_digest


def _views(pack, layer):
    source = pack[P.ROT]
    views = [
        dict(
            source=source["source"][layer],
            truth=source["source_truth"],
            valid=source["source_valid"],
            boxes=source["boxes"],
            ids=source["ids"],
            split=source["split"],
            query_kind="source",
        )
    ]
    for g in P:
        current = pack[g]
        views.append(
            dict(
                source=current["target"][layer],
                truth=current["truth"],
                valid=current["valid"],
                boxes=current["boxes"],
                ids=current["ids"],
                split=current["split"],
                query_kind="primitive",
            )
        )
    return views


def _ids_sha(identities):
    return hashlib.sha256("\n".join(identities).encode()).hexdigest()


def _source_dataset(train, micro_batch):

    result = copy.copy(train)
    result.cfg = copy.deepcopy(train.cfg)
    result.cfg["train"]["micro_batch_size"] = micro_batch
    result.set_epoch(0)
    return result


def _training_coefficients(saved_head, channels):
    state = saved_head.state_dict() if isinstance(saved_head, nn.Module) else saved_head
    if set(state) != {"readout.weight", "readout.bias"}:
        raise ValueError("Require the unchanged four-output affine checkpoint head")
    weight, bias = state["readout.weight"], state["readout.bias"]
    if (
        weight.shape != (4, channels)
        or bias.shape != (4,)
        or not all(torch.isfinite(value).all() for value in (weight, bias))
    ):
        raise ValueError("Checkpoint task head has incompatible or nonfinite values")
    return (
        torch.cat((weight.detach().cpu().T, bias.detach().cpu()[None]), 0)
        .float()
        .clone()
    )


def _expanded_box(model, train, indices, device, ridge, micro_batch):
    channels = model.channels
    grams = torch.zeros(5, channels + 1, channels + 1, dtype=torch.float64)
    crosses = torch.zeros(5, channels + 1, 1, dtype=torch.float64)
    seconds, means = torch.zeros(5, dtype=torch.float64), torch.zeros(
        5, dtype=torch.float64
    )
    annotated, identities, patch_observations = 0, [], 0
    for start in range(0, len(indices), min(128, micro_batch * 4)):
        batch_indices = indices[start : start + min(128, micro_batch * 4)]
        pack = extract(model, train, batch_indices, device)
        views = _views(pack, model.carrier_layer)
        identities.extend(views[0]["ids"])
        count = int(views[0]["boxes"].bool().sum())
        annotated += count
        if count:
            for index, view in enumerate(views):
                G, C, constant = probe_moments([view], True)
                grams[index] += G * count
                crosses[index] += C * count
                means[index] += constant[0] * count
                rows = view["boxes"].bool()
                mask = view["valid"][rows].double()
                y = view["truth"][rows, :, 3].double()
                seconds[index] += ((y.square() * mask).sum(1) / mask.sum(1)).sum()
                patch_observations += int(mask.sum())
        del pack, views
    metadata = dict(
        split="train",
        originals=len(identities),
        annotated_originals=annotated,
        original_ids_sha256=_ids_sha(identities),
        views=5,
        ridge=ridge,
        box_valid_patch_observations=patch_observations,
        query_fit="source and four true single-primitive endpoints; no action/DEV/word fit",
        weighting="equal annotated original, equal view, equal valid patch",
        float64_streaming_moments=True,
        bias_penalized=False,
    )
    if not annotated:
        metadata.update(
            box_constant_TRAIN=None, fit_risk=dict(box_MSE=None, per_view_box_MSE=None)
        )
        return None, metadata
    grams /= annotated
    crosses /= annotated
    seconds /= annotated
    means /= annotated
    G, C = grams.mean(0), crosses.mean(0)
    coefficients = solve_probe(G, C, ridge)

    risks = torch.stack(
        [
            (
                coefficients.T @ grams[i] @ coefficients
                - 2 * coefficients.T @ crosses[i]
            ).squeeze()
            + seconds[i]
            for i in range(5)
        ]
    )
    if float(risks.min()) < -1e-8:
        raise ValueError("Negative box fitting risk from inconsistent moments")
    risks = risks.clamp_min(0)
    metadata.update(
        box_constant_TRAIN=float(means.mean()),
        fit_risk=dict(box_MSE=float(risks.mean()), per_view_box_MSE=risks.tolist()),
    )
    return coefficients[:, 0].float(), metadata


@torch.no_grad()
def prepare_heads(
    model,
    saved_head,
    train,
    cfg,
    device,
    probe_originals=512,
    box_probe_originals=2048,
    micro_batch=32,
):
    """Return training readouts and the source-feature variance."""
    if (
        train.split != "train"
        or any(
            not isinstance(n, int) or n < 2
            for n in (probe_originals, box_probe_originals)
        )
        or not isinstance(micro_batch, int)
        or micro_batch < 1
    ):
        raise ValueError(
            "Require TRAIN originals and positive probe/evaluation budgets"
        )
    if box_probe_originals < probe_originals or len(train) < box_probe_originals:
        raise ValueError(
            "Expanded box budget must cover the balanced probe and exist in TRAIN"
        )
    device = torch.device(device)
    source_data = _source_dataset(train, micro_batch)
    indices = choose_indices(source_data, box_probe_originals, cfg["seed"] + 704)
    small_indices = indices[:probe_originals]
    modes = [(module, module.training) for module in model.modules()]
    before = tensor_digest(list(model.state_dict().items()))
    training_q = _training_coefficients(saved_head, model.channels)
    saved_head_digest = tensor_digest([("head", training_q)])
    model.eval()
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            pack = extract(model, source_data, small_indices, device)
            views = _views(pack, model.carrier_layer)
            balanced, metadata = fit_probe(views, cfg["evaluation"]["probe_ridge"])
            metadata.update(
                original_ids_sha256=_ids_sha(views[0]["ids"]),
                query_fit="source and four true single-primitive endpoints; no action/DEV/word fit",
            )
            source = views[0]
            spectrum = carrier_channel_spectrum(source["source"], source["valid"])
            normalizer = spectrum["trace"]
            if not normalizer > 0:
                raise ValueError(
                    "TRAIN source variance must be positive for action qualification"
                )
            del source, views, pack
            box_column, expanded_metadata = _expanded_box(
                model,
                source_data,
                indices,
                device,
                cfg["evaluation"]["probe_ridge"],
                micro_batch,
            )
        expanded = balanced.clone()
        if box_column is not None:
            expanded[:, 3] = box_column
        expanded_metadata.update(
            RGB_columns_from="balanced_TRAIN_q",
            RGB_fit_originals=probe_originals,
            RGB_columns_bitwise_identical=True,
        )
        if not torch.equal(expanded[:, :3], balanced[:, :3]):
            raise ValueError("Expanded box probe changed RGB coefficients")
        after = tensor_digest(list(model.state_dict().items()))
        if (
            before != after
            or tensor_digest(
                [("head", _training_coefficients(saved_head, model.channels))]
            )
            != saved_head_digest
        ):
            raise ValueError(
                "Encoder/projector or checkpoint head changed during probe preparation"
            )
        return (
            dict(
                training_q=training_q,
                balanced_TRAIN_q=balanced,
                expanded_box_TRAIN_q=expanded,
            ),
            dict(
                balanced_TRAIN_q=metadata,
                expanded_box_TRAIN_q=expanded_metadata,
                source_TRAIN_normalization=dict(
                    trace=normalizer,
                    spectrum=spectrum,
                    original_ids_sha256=metadata["original_ids_sha256"],
                    epoch=0,
                    scope="Source TRAIN carrier; per-position centered across independent originals",
                ),
                RGB_columns_bitwise_identical=True,
                encoder_and_checkpoint_head_bitwise_unchanged=True,
                predictor_loss_uses_these_heads=False,
                fit_partition="train",
                evaluation_or_words_fitted=False,
            ),
            normalizer,
        )
    finally:
        for module, mode in modes:
            module.training = mode


def _heatmap(values, width, height):

    z = values.detach().float().cpu().reshape(height, width).clamp(0, 1)
    color = torch.stack((z, 0.3 * (1 - (2 * z - 1).abs()), 1 - z), -1)
    return Image.fromarray((color * 255).round().byte().numpy())


@torch.no_grad()
def render_probe_review(model, heads, dev, indices, path, device):
    """Display endpoint boxes and readout heatmaps."""
    if dev.split != "dev" or len(indices) != 3 or len(set(indices)) != 3:
        raise ValueError("Probe review requires three distinct DEV originals")
    required = ("training_q", "balanced_TRAIN_q", "expanded_box_TRAIN_q")
    if any(name not in heads for name in required):
        raise ValueError("Review requires training, balanced and expanded-box probes")
    p, device = dev.protocol, torch.device(device)
    samples = [build_action_sample(dev, index) for index in indices]
    before = tensor_digest(list(model.state_dict().items()))
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.autocast(device_type=device.type, enabled=False):
            features = model(
                torch.cat([sample["acted"] for sample in samples]).to(device)
            ).cpu()
        width, height = p.image_hw[1], p.image_hw[0]
        labels = (
            "source",
            "true pan endpoint",
            "true box occupancy",
            "training q",
            "balanced TRAIN q",
            "expanded box q",
        )
        sheet = Image.new("RGB", (len(labels) * width, 3 * (height + 32)), "black")
        drawing = ImageDraw.Draw(sheet)
        for row, sample in enumerate(samples):
            tiles = [display_rgb(sample["source"], p), display_rgb(sample["acted"], p)]
            annotated = bool(sample["boxes"][0])
            if annotated:
                tiles.append(
                    _heatmap(
                        sample["truth_action"][0, :, 3], p.patch_hw[1], p.patch_hw[0]
                    ).resize((width, height), Image.Resampling.NEAREST)
                )
            else:
                tiles.append(Image.new("RGB", (width, height), (70, 70, 70)))
            for name in required:
                q = heads[name].detach().float().cpu()
                prediction = features[row] @ q[:-1, 3] + q[-1, 3]
                tiles.append(
                    _heatmap(prediction, p.patch_hw[1], p.patch_hw[0]).resize(
                        (width, height), Image.Resampling.NEAREST
                    )
                )
            for column, (label, tile) in enumerate(zip(labels, tiles)):
                x, y = column * width, row * (height + 32)
                drawing.text(
                    (x + 2, y + 2),
                    label if column != 2 or annotated else "NO GT ANNOTATION",
                    fill="white",
                )
                sheet.paste(tile, (x, y + 32))
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(path)
        if before != tensor_digest(list(model.state_dict().items())):
            raise ValueError("Frozen encoder changed while rendering probe review")
        return dict(
            path=str(path),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            ids=[sample["id"] for sample in samples],
            genuine_annotations=[bool(sample["boxes"][0]) for sample in samples],
            encoder_bitwise_unchanged=True,
            predictor_used=False,
            heatmap="red=1 occupancy, blue=0 occupancy",
            display_clipped=True,
            metrics_clipped=False,
            direct_visual_review="pending",
        )
    finally:
        for module, mode in modes:
            module.training = mode
