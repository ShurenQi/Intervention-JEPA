"""Matched action pairs and action-intervention squares.

Observations share one source image; actions are sampled from fixed
geometric supports.
"""

import hashlib
from pathlib import Path

from PIL import Image, ImageDraw
import torch

from worldrep.data.controlled.protocol import RigidPrimitive as P
from worldrep.data.controlled.protocol import State
from worldrep.data.controlled.protocol import correspondence
from worldrep.data.controlled.protocol import render
from worldrep.data.controlled.protocol import sample_actions
from worldrep.data.controlled.protocol import transport_action


def _validate_protocol(dataset):
    if dataset.protocol.primitives is not P:
        raise ValueError("Action training requires the rotation-mirror-v1 protocol")


def _validate_action(action, radius=None):
    if action.ndim != 2 or action.shape[1] != 2 or not torch.isfinite(action).all():
        raise ValueError("Candidate actions must be finite [B,2]")
    if action.requires_grad:
        raise ValueError("Known action geometry must not be learned")
    if radius is not None and torch.any(action.abs() > radius + 1e-7):
        raise ValueError("Action is outside the unchanged protocol support")


def mapping_for_action(action, patch_hw):
    """Construct the target-to-source grid for the supplied action."""
    _validate_action(action)
    canonical = State.initial(
        torch.zeros_like(action),
        torch.eye(2, dtype=action.dtype, device=action.device)[None].expand(
            len(action), 2, 2
        ),
    )
    return correspondence(canonical, canonical.act(action), tuple(patch_hw))


def render_world(dataset, index, epoch):
    _validate_protocol(dataset)
    if not isinstance(epoch, int) or epoch < 0:
        raise ValueError("Action epoch must be a nonnegative integer")
    previous = dataset.epoch
    try:
        dataset.set_epoch(epoch)
        image, state, _, _, boxes = dataset.world(index)
    finally:
        dataset.set_epoch(previous)
    identity = dataset.records[index]["id"]
    return image, state, boxes, identity


def _action(dataset, state, identity, epoch, supplied):
    if supplied is None:
        text = f"{dataset.cfg['seed']}:{identity}:{epoch}:frozen-action-v1"
        seed = int(hashlib.sha256(text.encode()).hexdigest()[:16], 16) % (2**63 - 1)
        generator = torch.Generator(device=state.c.device).manual_seed(seed)
        value = sample_actions(1, dataset.protocol, state.c, generator=generator)
    else:
        value = torch.as_tensor(supplied, dtype=state.c.dtype, device=state.c.device)
    _validate_action(value, dataset.protocol.action_radius)
    if value.shape != (1, 2):
        raise ValueError("One source original requires action [1,2]")
    return value.clone()


def _available(boxes):
    return (boxes[..., 2:] > boxes[..., :2]).all(-1).any(-1)


def _map_fields(prefix, mapping):
    return {prefix + "_grid": mapping.grid, prefix + "_valid": mapping.valid}


def build_action_sample(dataset, index, epoch=0, *, action=None):
    """Render a source image and its pan-action endpoint.

    The opposite action defines the wrong-condition control. Scoring uses
    the common visible support of the true, opposite and zero actions.
    """
    image, state, boxes, identity = render_world(dataset, index, epoch)
    p = dataset.protocol
    a = _action(dataset, state, identity, epoch, action)
    source, truth0 = render(image, state, p, boxes)
    acted, truth_action = render(image, state.act(a), p, boxes)
    wrong, zero = -a, torch.zeros_like(a)
    true_map = mapping_for_action(a, p.patch_hw)
    wrong_map = mapping_for_action(wrong, p.patch_hw)
    zero_map = mapping_for_action(zero, p.patch_hw)
    score_valid = true_map.valid & wrong_map.valid & zero_map.valid
    if not score_valid.any(1).all():
        raise ValueError("No shared true/opposite/zero action scoring support")
    return dict(
        source=source,
        acted=acted,
        truth0=truth0,
        truth_action=truth_action,
        boxes=_available(boxes),
        id=identity,
        action=a,
        wrong_action=wrong,
        zero_action=zero,
        score_valid=score_valid,
        **_map_fields("action", true_map),
        **_map_fields("wrong", wrong_map),
        **_map_fields("zero", zero_map),
    )


def require_same_state(left, right):
    for name in ("c", "frame", "gain", "bias"):
        if not torch.allclose(
            getattr(left, name), getattr(right, name), rtol=0, atol=2e-6
        ):
            raise ValueError(
                "Action/intervention paths have different physical endpoints"
            )


def path_support(first, second, patch_hw, *, primitive=None):
    """Intersect visibility along both action-intervention paths.

    D4 transformations permute patch visibility; photometric transformations
    leave visibility unchanged.
    """
    h, w = patch_hw
    if (
        first.valid.dtype != torch.bool
        or second.valid.dtype != torch.bool
        or first.valid.shape != second.valid.shape
        or first.valid.ndim != 2
        or first.valid.shape[1] != h * w
    ):
        raise ValueError("Square paths require matching Boolean patch masks")
    if primitive is None:
        if not first.valid.all():
            raise ValueError("First intervention must cover the complete patch lattice")
        return second.valid.clone()
    if not isinstance(primitive, P):
        raise ValueError("Known second intervention must use rotation-mirror-v1")
    available = first.valid.reshape(-1, h, w)
    if primitive == P.ROT:
        if h != w:
            raise ValueError("Rigid rotation requires a square patch lattice")
        available = torch.rot90(available, 1, (1, 2))
    elif primitive == P.MIRROR:
        available = available.flip(-1)
    return second.valid & available.reshape_as(first.valid)


def square_sample(dataset, index, g, epoch=0, *, action=None):
    """Render both action-intervention paths and their shared true endpoint.

    Prefixes distinguish intervention, action, after_intervention_action and
    after_action_intervention branches. square_valid includes every
    interpolation stencil along both paths.
    """
    image, state, boxes, identity = render_world(dataset, index, epoch)
    p = dataset.protocol
    p.validate_primitive(g)
    a = _action(dataset, state, identity, epoch, action)
    ag = transport_action(a, g, p)
    sa, sg = state.act(a), state.intervene(g, p)
    action_first, intervention_first = sa.intervene(g, p), sg.act(ag)
    require_same_state(action_first, intervention_first)
    source, truth0 = render(image, state, p, boxes)
    acted, truth_action = render(image, sa, p, boxes)
    intervened, truth_intervention = render(image, sg, p, boxes)
    star_a, truth_star_a = render(image, action_first, p, boxes)
    star_g, truth_star_g = render(image, intervention_first, p, boxes)
    if not torch.allclose(star_a, star_g, rtol=0, atol=1e-5) or not torch.allclose(
        truth_star_a, truth_star_g, rtol=0, atol=1e-5
    ):
        raise ValueError(
            "True pixels or outcomes disagree at the common square endpoint"
        )
    ga = mapping_for_action(a, p.patch_hw)
    gg = correspondence(state, sg, p.patch_hw)
    gga = mapping_for_action(ag, p.patch_hw)
    gag = correspondence(sa, action_first, p.patch_hw)
    direct = correspondence(state, action_first, p.patch_hw, path=(sa, sg))
    square_valid = (
        direct.valid
        & path_support(gg, gga, p.patch_hw)
        & path_support(ga, gag, p.patch_hw, primitive=P(int(g)))
    )
    if not square_valid.any(1).all():
        raise ValueError("No jointly observable two-path square support")
    return dict(
        source=source,
        acted=acted,
        intervened=intervened,
        star=star_a,
        star_action_first=star_a,
        star_intervention_first=star_g,
        truth0=truth0,
        truth_action=truth_action,
        truth_intervention=truth_intervention,
        truth_star=truth_star_a,
        truth_star_action_first=truth_star_a,
        truth_star_intervention_first=truth_star_g,
        boxes=_available(boxes),
        id=identity,
        action=a,
        transported_action=ag,
        primitive=torch.tensor([int(g)], dtype=torch.long),
        square_valid=square_valid,
        **_map_fields("intervention", gg),
        **_map_fields("action", ga),
        **_map_fields("after_intervention_action", gga),
        **_map_fields("after_action_intervention", gag),
        **_map_fields("direct", direct),
    )


def collate(samples):
    """Collate tensor fields while preserving image-ID order."""
    if not samples or any(set(sample) != set(samples[0]) for sample in samples):
        raise ValueError("Require nonempty samples with the identical field schema")
    ids = tuple(sample["id"] for sample in samples)
    if len(set(ids)) != len(ids):
        raise ValueError("Each action batch needs distinct original IDs")
    if any(
        not isinstance(sample[key], torch.Tensor)
        for sample in samples
        for key in sample
        if key != "id"
    ):
        raise ValueError("Action batches contain only tensors and IDs")
    return dict(
        ids=ids,
        **{
            key: torch.cat([sample[key] for sample in samples])
            for key in samples[0]
            if key != "id"
        },
    )


def data_digest(sample):
    """Hash pixels, labels, actions and geometry for each independent image."""
    identities = sample.get("ids", (sample["id"],) if "id" in sample else ())
    if not identities or len(set(identities)) != len(identities):
        raise ValueError("Data audit requires unique original IDs")
    fields = sorted(
        key for key, value in sample.items() if isinstance(value, torch.Tensor)
    )
    if any(len(sample[key]) != len(identities) for key in fields):
        raise ValueError(
            "Data audit tensors and original IDs have inconsistent batch sizes"
        )
    records = []
    for index, identity in enumerate(identities):
        digest = hashlib.sha256(identity.encode())
        for key in fields:
            value = sample[key][index : index + 1].detach().cpu().contiguous()
            digest.update(key.encode())
            digest.update(str((tuple(value.shape), value.dtype)).encode())
            digest.update(value.numpy().tobytes())
        records.append(dict(id=identity, sha256=digest.hexdigest()))
    joined = "\n".join(record["id"] + ":" + record["sha256"] for record in records)
    return dict(
        format="real-action-originals-v1",
        originals=len(records),
        sha256=hashlib.sha256(joined.encode()).hexdigest(),
        original_sha256=records,
    )


def display_rgb(pixels, protocol):

    mean = pixels.new_tensor(protocol.mean)[None, :, None, None]
    std = pixels.new_tensor(protocol.std)[None, :, None, None]
    linear = pixels * std + mean
    srgb = torch.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * linear.clamp_min(0).pow(1 / 2.4) - 0.055,
    )
    array = (srgb[0].permute(1, 2, 0).clamp(0, 1) * 255).round().byte().cpu().numpy()
    return Image.fromarray(array)


def contact_sheet(dataset, indices, path, epoch=0):
    """Render source, pan, opposite-action and intervention-square examples."""
    if len(indices) != 3 or len(set(indices)) != 3:
        raise ValueError("Contact sheet requires three distinct real originals")
    p = dataset.protocol
    width, height = p.image_hw[1], p.image_hw[0]
    labels = (
        "source",
        "pan a",
        "opposite -a",
        "ROT: a then g",
        "ROT: g then a^g",
        "ROT support",
        "MIRROR: a then g",
        "MIRROR: g then a^g",
        "MIRROR support",
    )
    sheet = Image.new("RGB", (len(labels) * width, 3 * (height + 28)), "black")
    drawing = ImageDraw.Draw(sheet)
    for row, index in enumerate(indices):
        action = build_action_sample(dataset, index, epoch)
        rotation = square_sample(dataset, index, P.ROT, epoch)
        mirror = square_sample(dataset, index, P.MIRROR, epoch)
        image, state, boxes, _ = render_world(dataset, index, epoch)
        wrong, _ = render(image, state.act(action["wrong_action"]), p, boxes)
        tiles = [
            display_rgb(value, p)
            for value in (
                action["source"],
                action["acted"],
                wrong,
                rotation["star_action_first"],
                rotation["star_intervention_first"],
            )
        ]
        for sample in (rotation, mirror):
            mask = Image.fromarray(
                sample["square_valid"][0].reshape(*p.patch_hw).byte().numpy() * 255
            )
            expanded = mask.convert("RGB").resize(
                (width, height), Image.Resampling.NEAREST
            )
            if sample is rotation:
                tiles.append(expanded)
            else:
                tiles.extend(
                    (
                        display_rgb(sample["star_action_first"], p),
                        display_rgb(sample["star_intervention_first"], p),
                        expanded,
                    )
                )
        for column, (label, tile) in enumerate(zip(labels, tiles)):
            x, y = column * width, row * (height + 28)
            drawing.text((x + 2, y + 2), label, fill="white")
            sheet.paste(tile, (x, y + 28))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(path)
    return dict(
        path=str(path),
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        ids=[dataset.records[index]["id"] for index in indices],
        actions=[
            build_action_sample(dataset, index, epoch)["action"][0].tolist()
            for index in indices
        ],
        mask_legend="white=both internal paths observable; black=excluded by geometry",
        direct_original_render=True,
        direct_visual_review="pending",
    )
