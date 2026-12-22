"""Global statistical-batch gradients for representation training."""

import torch
from worldrep.methods.baselines.lejepa import LeJEPALoss
from worldrep.methods.vision.invariants import require_deterministic_carrier
from worldrep.methods.vision.losses import first_order_terms
from worldrep.models.vision import image_views


def zero_order_objective(cfg, device):
    z = cfg["zero"]
    return LeJEPALoss(z["slices"], z["lamb"], z["t_max"], z["points"]).to(device)


def encoder_parameters(model):
    return [p for name, p in model.named_parameters() if "cva_module_proj" not in name]


def gradient_vector(parameters):
    return torch.cat(
        [
            (p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten()
            for p in parameters
        ]
    )


def backward_post(
    batch,
    model,
    head,
    relations,
    zero_loss,
    weights,
    cfg,
    device,
    step,
    *,
    after_zero=None,
    first_order_fn=None,
):
    first_order_fn = first_order_fn or first_order_terms
    require_deterministic_carrier(model)
    if batch.world.split != "train":
        raise ValueError("Posttraining gradients require TRAIN originals")
    count = len(batch.world.image_ids)
    if len(set(batch.world.image_ids)) != count:
        raise ValueError("Repeated originals in LeJEPA statistical batch")
    if any(
        world.image_ids != batch.world.image_ids or world.split != batch.world.split
        for world in batch.worlds
    ):
        raise ValueError(
            "Expanded worlds must preserve the same ordered distinct originals and split"
        )
    size = cfg["train"]["micro_batch_size"]
    selections = [slice(i, min(i + size, count)) for i in range(0, count, size)]
    n_global = cfg["views"]["global"]
    amp = dict(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=cfg["train"]["bf16"] and device.type == "cuda",
    )
    with torch.no_grad(), torch.autocast(**amp):
        values = [
            image_views(model, batch.views, part, n_global, device)
            for part in selections
        ]
    z = torch.cat(values, dim=1).detach().requires_grad_(True)
    loss0, zero_terms = zero_loss(z, n_global, step)
    if not torch.isfinite(loss0):
        raise FloatingPointError("Nonfinite LeJEPA objective; no optimizer step")
    (gradient,) = torch.autograd.grad(loss0, z)
    totals = dict(
        zero=float(loss0.detach()),
        **{k: float(v.detach()) for k, v in zero_terms.items()},
        fit1=0.0,
        nd1=0.0,
    )
    for part in selections:
        with torch.autocast(**amp):
            replay = image_views(model, batch.views, part, n_global, device)
        if cfg["train"].get("verify_cache", False):
            torch.testing.assert_close(
                replay.detach(), z[:, part].detach(), rtol=1e-5, atol=1e-5
            )

        (replay * gradient[:, part]).sum().backward()
    if after_zero is not None:
        after_zero()
    if weights.fit1 or weights.nd1:

        for world in batch.worlds:
            for part in selections:
                b = world.select(part).to(device, non_blocking=True)
                terms = first_order_fn(model, head, relations, b)
                first = weights.fit1 * terms["fit1"] + weights.nd1 * terms["nd1"]
                if not torch.isfinite(first):
                    raise FloatingPointError(
                        "Nonfinite first-order objective; no optimizer step"
                    )
                fraction = len(b.image_ids) / (count * len(batch.worlds))
                (fraction * first).backward()
                for name, value in terms.items():
                    totals[name] += fraction * float(value.detach())
    totals["core"] = (
        totals["zero"] + weights.fit1 * totals["fit1"] + weights.nd1 * totals["nd1"]
    )
    return totals
