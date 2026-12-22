"""Distributed global-batch losses and orthogonal relation estimates."""

from contextlib import nullcontext
from worldrep.common.io import write_json as _write_json
from worldrep.common.io import write_tensor as _write_tensor
import torch
from torch import nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def active():
    return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1


def rank():
    return dist.get_rank() if active() else 0


def size():
    return dist.get_world_size() if active() else 1


def leader():
    return rank() == 0


def write_json(path, value):
    if leader():
        _write_json(path, value)


def write_tensor(path, value):
    if leader():
        _write_tensor(path, value)


def objects(value):
    if not active():
        return [value]
    result = [None] * size()
    dist.all_gather_object(result, value)
    return result


def broadcast(value):
    if not active():
        return value
    payload = [value if leader() else None]
    dist.broadcast_object_list(payload, src=0)
    return payload[0]


def leader_call(function, *args, **kwargs):
    """Execute on rank zero and broadcast its result or exception."""
    if not active():
        return function(*args, **kwargs)
    result, error = None, None
    if leader():
        try:
            result = function(*args, **kwargs)
        except Exception as exception:
            error = f"{type(exception).__name__}: {exception}"
    result, error = broadcast((result, error))
    if error is not None:
        raise RuntimeError(f"Rank0 {function.__name__} failed: {error}")
    return result


def partition(n, worker=None, workers=None):
    worker = rank() if worker is None else worker
    workers = size() if workers is None else workers
    q, r = divmod(n, workers)
    start = worker * q + min(worker, r)
    return slice(start, start + q + int(worker < r))


def gather_projector(local):
    """Gather projector values in global original order."""
    counts = objects(local.shape[1])
    maximum = max(counts)
    padded = local.new_zeros(local.shape[0], maximum, local.shape[2])
    padded[:, : local.shape[1]].copy_(local)
    if active():
        gathered = [torch.empty_like(padded) for _ in counts]
        dist.all_gather(gathered, padded.contiguous())
    else:
        gathered = [padded]
    result = torch.cat([x[:, :n] for x, n in zip(gathered, counts)], dim=1)
    start = sum(counts[: rank()])
    own = slice(start, start + counts[rank()])
    return result.detach().requires_grad_(True), own, counts


class EncoderDispatch(nn.Module):
    def __init__(self, state):
        super().__init__()
        self.state = state

    def forward(self, pixels, zero=False):
        return self.state.zero_embeddings(pixels) if zero else self.state(pixels)


class DistributedState:
    """Representation interface for distributed training."""

    distributed = True

    def __init__(self, state, device):
        self.base = state
        ids = [device.index] if device.type == "cuda" else None
        self.ddp = DDP(
            EncoderDispatch(state),
            device_ids=ids,
            broadcast_buffers=False,
            find_unused_parameters=True,
            gradient_as_bucket_view=True,
        )

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __call__(self, pixels):
        return self.ddp(pixels, False) if torch.is_grad_enabled() else self.base(pixels)

    def zero_embeddings(self, pixels):
        return (
            self.ddp(pixels, True)
            if torch.is_grad_enabled()
            else self.base.zero_embeddings(pixels)
        )

    def no_sync(self):
        return self.ddp.no_sync()


class DistributedHead:
    def __init__(self, head, device):
        self.base = head
        ids = [device.index] if device.type == "cuda" else None
        self.ddp = DDP(
            head, device_ids=ids, broadcast_buffers=False, gradient_as_bucket_view=True
        )

    def __getattr__(self, name):
        return getattr(self.base, name)

    def __call__(self, value):
        return self.ddp(value) if torch.is_grad_enabled() else self.base(value)

    def no_sync(self):
        return self.ddp.no_sync()


def wrap(model, head, device):
    return (
        (DistributedState(model, device), DistributedHead(head, device))
        if active()
        else (model, head)
    )


def unwrap(model):
    return getattr(model, "base", model)


def backward_distributed(
    batch, model, head, R, zero_loss, weights, cfg, device, step, *, audit=False
):
    """Accumulate the global zero-order and first-order gradients.

    Uneven ranks are weighted by their original counts. The head synchronizes
    on the final first-order microbatch and the encoder on the final replay."""
    from worldrep.models.vision import image_views
    from worldrep.methods.vision.losses import first_order_terms
    from worldrep.experiments.internal.representation.objectives import gradient_vector
    from worldrep.experiments.internal.representation.objectives import encoder_parameters
    from worldrep.methods.vision.invariants import require_deterministic_carrier

    require_deterministic_carrier(model)
    valid_worlds = batch.world.split == "train" and all(
        world.image_ids == batch.world.image_ids and world.split == batch.world.split
        for world in batch.worlds
    )
    metadata = objects((list(batch.world.image_ids), len(batch.worlds), valid_worlds))
    if (
        not all(item[2] for item in metadata)
        or len({item[1] for item in metadata}) != 1
    ):
        raise ValueError(
            "DDP worlds must preserve ordered originals and equal intervention coverage"
        )
    identities = sum([item[0] for item in metadata], [])
    n = len(identities)
    if len(set(identities)) != n or n != cfg["train"]["batch_size"]:
        raise ValueError(
            "DDP must retain the exact distinct-original statistical batch"
        )
    micro = cfg["train"]["micro_batch_size"]
    selections = [
        slice(i, min(i + micro, len(batch.world.image_ids)))
        for i in range(0, len(batch.world.image_ids), micro)
    ]
    amp = dict(
        device_type=device.type,
        dtype=torch.bfloat16,
        enabled=cfg["train"]["bf16"] and device.type == "cuda",
    )
    with torch.no_grad(), torch.autocast(**amp):
        cached = torch.cat(
            [
                image_views(model, batch.views, part, cfg["views"]["global"], device)
                for part in selections
            ],
            dim=1,
        )
    global_z, own, counts = gather_projector(cached)
    loss0, terms0 = zero_loss(global_z, cfg["views"]["global"], step)
    if not torch.isfinite(loss0):
        raise FloatingPointError("Nonfinite GLOBAL LeJEPA objective")
    (gradient,) = torch.autograd.grad(loss0, global_z)

    gradient = gradient[:, own] * size()
    totals = dict(
        zero=float(loss0.detach()),
        **{k: float(v.detach()) for k, v in terms0.items()},
        fit1=0.0,
        nd1=0.0,
    )
    if weights.fit1 or weights.nd1:
        for wi, world in enumerate(batch.worlds):
            for pi, part in enumerate(selections):
                final_head = wi == len(batch.worlds) - 1 and pi == len(selections) - 1
                with model.no_sync(), nullcontext() if final_head else head.no_sync():
                    b = world.select(part).to(device, non_blocking=True)
                    terms = first_order_terms(model, head, R, b)
                    fraction = len(b.image_ids) / (n * len(batch.worlds))
                    first = weights.fit1 * terms["fit1"] + weights.nd1 * terms["nd1"]
                    if not torch.isfinite(first):
                        raise FloatingPointError("Nonfinite DDP first-order objective")
                    (size() * fraction * first).backward()
                    for key, value in terms.items():
                        totals[key] += fraction * float(value.detach())
    first_gradient = None
    if audit:
        first_gradient = gradient_vector(encoder_parameters(model)).clone()
        dist.all_reduce(first_gradient)
        first_gradient.div_(size())
    for index, part in enumerate(selections):
        with nullcontext() if index == len(selections) - 1 else model.no_sync():
            with torch.autocast(**amp):
                replay = image_views(
                    model, batch.views, part, cfg["views"]["global"], device
                )
            if cfg["train"].get("verify_cache", False):
                torch.testing.assert_close(
                    replay.detach(), cached[:, part], rtol=1e-5, atol=1e-5
                )
            (replay * gradient[:, part]).sum().backward()
    first_values = torch.tensor(
        [totals["fit1"], totals["nd1"]], device=device, dtype=torch.float64
    )
    dist.all_reduce(first_values)
    totals.update(fit1=float(first_values[0]), nd1=float(first_values[1]))
    totals["core"] = (
        totals["zero"] + weights.fit1 * totals["fit1"] + weights.nd1 * totals["nd1"]
    )
    if audit:
        g0 = gradient_vector(encoder_parameters(model)) - first_gradient
        totals.update(
            encoder_zero_gradient_norm=float(g0.norm()),
            encoder_weighted_first_gradient_norm=float(first_gradient.norm()),
            encoder_first_to_zero_gradient_ratio=float(
                first_gradient.norm() / g0.norm().clamp_min(1e-30)
            ),
            encoder_zero_first_gradient_cosine=(
                float(torch.nn.functional.cosine_similarity(g0, first_gradient, dim=0))
                if (weights.fit1 or weights.nd1)
                else None
            ),
        )
    totals.update(
        global_statistical_batch=n,
        originals_per_rank=counts,
        distributed_world_size=size(),
    )
    return totals


def gather_rng(device):
    own = dict(
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    )
    return objects(own)


def restore_rank_rng(states, device):
    if len(states) != size():
        raise ValueError(
            "Resume requires the saved DDP world size; no silent repartition"
        )
    own = states[rank()]
    torch.set_rng_state(own["cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(own["cuda"], device)


def reduce_moments(statistics):
    """Sum sufficient statistics and normalize by the global original count."""
    keys = ("c", "gram", "cross", "xsum", "ysum", "ysq", "mass", "fit_constant")
    for st in statistics:
        values = [getattr(st, key) for key in keys]
        flat = torch.cat([v.reshape(-1) for v in values])
        dist.all_reduce(flat)
        offset = 0
        for value in values:
            count = value.numel()
            value.copy_(flat[offset : offset + count].reshape_as(value))
            offset += count
        st.ids = sum(objects(st.ids), [])
        if len(set(st.ids)) != len(st.ids):
            raise ValueError("Repeated original across distributed R shards")
    return statistics


def solve_R(statistics, head, weights, previous, steps, *, feature_seed=True):
    """Solve primitive relations across ranks and share the resulting bank."""
    from worldrep.methods.vision.relations import solve_joint_relations

    local_reports = {}
    matrices = previous.clone()
    for g, st in enumerate(statistics):
        if g % size() == rank():
            value, info = solve_joint_relations(
                [st],
                unwrap(head),
                weights,
                steps=steps,
                previous=previous[g : g + 1],
                feature_seed=feature_seed,
            )
            matrices[g].copy_(value[0])
            local_reports[g] = info["per_primitive"][0]
    for g in range(len(statistics)):
        dist.broadcast(matrices[g], src=g % size())
    reports = {
        g: report for group in objects(local_reports) for g, report in group.items()
    }
    return (
        matrices,
        dict(
            optimizer="joint",
            partition="train",
            head="current training OutcomeHead; frozen; shared across DDP ranks",
            fit1_weight=weights.fit1,
            nd1_weight=weights.nd1,
            seed_policy=(
                "feature_procrustes_or_previous" if feature_seed else "previous_only"
            ),
            per_primitive=[reports[g] for g in range(len(statistics))],
            distributed_world_size=size(),
            moment_reduction="global raw SUM/equal original mean",
            stability_scope="Procrustes seed theorem does not cover joint optimization",
        ),
    )
