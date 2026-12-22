"""Prepare shared E/q/R states and train representation ablations."""

from worldrep.experiments.internal.representation.identity import model_digest
from worldrep.common.provenance import source_hashes
from worldrep.common.io import utc
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import torch
from PIL import Image
from worldrep.models.vision import load_pretrained
from worldrep.data.controlled.protocol import linear_to_srgb
from worldrep.data.controlled.representation import LeJEPAData
from worldrep.data.controlled.representation import ZeroOrderData
from worldrep.data.controlled.representation import Originals
from worldrep.data.controlled.representation import materialize_observations
from worldrep.data.controlled.representation import collate_post
from worldrep.data.controlled.representation import training_loader
from worldrep.models.vision import image_views
from worldrep.data.controlled.loader import configure_cpu_affinity
from worldrep.methods.vision.losses import first_order_terms
from worldrep.experiments.internal.representation.objectives import (
    backward_post, encoder_parameters, gradient_vector, zero_order_objective,
)
from worldrep.experiments.internal.representation.distributed import write_json, write_tensor
import worldrep.experiments.internal.representation.distributed as ddp
from worldrep.common.paths import local_path
from worldrep.data.controlled.dataset import content_signature
from worldrep.common.paths import metrics_path
from worldrep.models.readouts import OutcomeHead
from worldrep.methods.vision.objectives import LossWeights
from worldrep.data.controlled.loader import calibration_loader
from worldrep.data.controlled.loader import contain_worker_processes
from worldrep.data.controlled.loader import close_iterator
from worldrep.data.controlled.loader import RepeatedCalibration
from worldrep.methods.vision.relations import collect_relation_moments
from worldrep.methods.vision.relations import solve_joint_relations

from worldrep.experiments.internal.metrics import choose_indices
from worldrep.experiments.internal.metrics import readout
from worldrep.experiments.internal.metrics import head_from_coefficients
from worldrep.data.controlled.dataset import ControlledImageNet
from worldrep.data.controlled.protocol import RigidPrimitive as P
from worldrep.data.controlled.protocol import RigidProtocol
from worldrep.data.controlled.protocol import render
from worldrep.data.controlled.protocol import transport_action
from worldrep.data.controlled.protocol import apply_word
from worldrep.data.controlled.protocol import warp
from PIL import ImageDraw

JOINT_ARMS = ("joint", "anchor", "zero")
DEFAULT_JOINT_ARMS = ("joint", "zero")


def validate_data(cfg):
    path = local_path(cfg["data"]["index"])
    index = json.loads(path.read_text(encoding="utf-8"))
    records = index["records"]
    if len(set((r["id"] for r in records))) != len(records) or len(
        set((r["content_sha256"] for r in records))
    ) != len(records):
        raise ValueError("Duplicate original/content across partitions")
    classes = local_path(cfg["data"]["classes"]).read_text(encoding="utf-8").split()
    if index["classes"] != classes or len(classes) != 100:
        raise ValueError("ImageNet100 class protocol mismatch")
    for r in records:
        relative = Path(r["image"])
        if (
            relative.is_absolute()
            or ".." in relative.parts
            or (not str(relative).startswith("data"))
        ):
            raise ValueError("Invalid dataset path")
        if (r["split"] == "test") != r["id"].startswith("val:"):
            raise ValueError("Official validation must remain TEST")
        if r["id"].split(":")[1] != classes[r["label"]]:
            raise ValueError("Class labels do not match original IDs")
    with ThreadPoolExecutor(max_workers=8) as executor:
        if not all(executor.map(lambda r: local_path(r["image"]).is_file(), records)):
            raise FileNotFoundError("Original image missing")
    selected = torch.randperm(
        len(records), generator=torch.Generator().manual_seed(cfg["seed"] + 901)
    )[:96].tolist()
    for i in selected:
        r = records[i]
        if content_signature(local_path(r["image"])) != r["content_sha256"]:
            raise ValueError("Decoded source content changed: " + r["id"])
    return dict(
        counts=dict(Counter((r["split"] for r in records))),
        index_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        all_original_paths_exist=True,
        independent_decoded_content=True,
        sampled_decodes=96,
        official_test_evaluated=False,
        pretraining_overlap="DEV original images may be in external ImageNet1K pretraining; DEV is held out from posttraining, not from all pretraining",
    )


def sum_preparation_gradients(parameters):
    """Sum preparation gradients across rank shards."""
    if not ddp.active():
        return
    parameters = list(parameters)
    flat = gradient_vector(parameters)
    torch.distributed.all_reduce(flat)
    offset = 0
    for parameter in parameters:
        count = parameter.numel()
        parameter.grad = flat[offset : offset + count].reshape_as(parameter).clone()
        offset += count


def preparation_batch_count(batch, cfg, *, require_configured_batch=True):
    """Count originals across the distributed statistical batch."""
    worlds = batch.worlds if hasattr(batch, "worlds") else (batch,)
    first = worlds[0]
    valid = first.split == "train" and all(
        (
            world.image_ids == first.image_ids and world.split == first.split
            for world in worlds
        )
    )
    rows = ddp.objects((list(first.image_ids), len(worlds), valid))
    ids = sum([row[0] for row in rows], [])
    if not all((row[2] for row in rows)) or len({row[1] for row in rows}) != 1:
        raise ValueError(
            "Preparation worlds must preserve ordered TRAIN originals and coverage"
        )
    if len(set(ids)) != len(ids) or (
        require_configured_batch and len(ids) != cfg["train"]["batch_size"]
    ):
        raise ValueError(
            "Preparation requires the exact global distinct-original batch"
        )
    return len(ids)


def backward_preparation_zero(batch, model, head, R, zero, cfg, device, step):
    """Accumulate zero-order gradients over the global batch."""
    from worldrep.methods.vision.invariants import require_deterministic_carrier

    require_deterministic_carrier(model)
    if not ddp.active():
        backward_post(
            batch, model, head, R, zero, LossWeights(0, 0, 0), cfg, device, step
        )
        return
    micro = cfg["train"]["micro_batch_size"]
    selections = [
        slice(i, i + micro) for i in range(0, len(batch.world.image_ids), micro)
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
    global_z, own, _ = ddp.gather_projector(cached)
    objective, _ = zero(global_z, cfg["views"]["global"], step)
    if not torch.isfinite(objective):
        raise FloatingPointError("Nonfinite global preparation SIGReg objective")
    (gradient,) = torch.autograd.grad(objective, global_z)
    gradient = gradient[:, own]
    for part in selections:
        with torch.autocast(**amp):
            replay = image_views(
                model, batch.views, part, cfg["views"]["global"], device
            )
        if cfg["train"].get("verify_cache", False):
            torch.testing.assert_close(
                replay.detach(), cached[:, part], rtol=1e-05, atol=1e-05
            )
        (replay * gradient[:, part]).sum().backward()
    sum_preparation_gradients(encoder_parameters(model))


def restore_training_rng(saved, setup, device):
    """Restore the rank-specific initialization or checkpoint random state."""
    if saved is not None and "rng_by_rank" in saved:
        ddp.restore_rank_rng(saved["rng_by_rank"], device)
    elif setup.get("preparation_world_size", 1) > 1:
        ddp.restore_rank_rng(setup["rng_by_rank"], device)
    elif ddp.active():
        state = (saved or setup)["rng"]
        torch.set_rng_state(state["cpu"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda"][0], device)
    else:
        restore_rng((saved or setup)["rng"], device)


def calibrate_weights(
    cfg, model, head, R, zero, dataset, device, *, loader_fn=training_loader
):
    norms = {k: [] for k in ("zero", "fit1", "nd1")}
    cosines = {k: [] for k in ("fit1", "nd1")}
    params = encoder_parameters(model)
    count = cfg["train"]["gradient_calibration_batches"]
    loader = (
        loader_fn(
            dataset,
            cfg,
            device,
            0,
            max_batches=count,
            rank=ddp.rank(),
            world_size=ddp.size(),
        )
        if loader_fn is training_loader
        else loader_fn(dataset, cfg, device, 0)
    )
    iterator = iter(loader)
    try:
        for index in range(count):
            batch = next(iterator)
            global_count = preparation_batch_count(batch, cfg)
            model.zero_grad(set_to_none=True)
            head.zero_grad(set_to_none=True)
            backward_preparation_zero(batch, model, head, R, zero, cfg, device, index)
            base = gradient_vector(params)
            norms["zero"].append(float(base.norm()))
            for key in ("fit1", "nd1"):
                model.zero_grad(set_to_none=True)
                head.zero_grad(set_to_none=True)
                n = len(batch.world.image_ids)
                for world in batch.worlds:
                    for start in range(0, n, cfg["train"]["micro_batch_size"]):
                        b = world.select(
                            slice(
                                start, min(start + cfg["train"]["micro_batch_size"], n)
                            )
                        ).to(device)
                        value = first_order_terms(model, head, R, b)[key]
                        (
                            len(b.image_ids)
                            / (global_count * len(batch.worlds))
                            * value
                        ).backward()
                sum_preparation_gradients(params)
                grad = gradient_vector(params)
                norms[key].append(float(grad.norm()))
                cosines[key].append(
                    float(torch.nn.functional.cosine_similarity(base, grad, dim=0))
                )
                del grad
            del base, batch
        if loader_fn is training_loader:
            if next(iterator, None) is not None:
                raise ValueError(
                    "Gradient calibration exceeded its declared batch count"
                )
    finally:
        close_iterator(iterator)
    model.zero_grad(set_to_none=True)
    head.zero_grad(set_to_none=True)
    averages = {k: sum(v) / len(v) for k, v in norms.items()}
    if any((not math.isfinite(v) or v <= 0 for v in averages.values())):
        raise ValueError("Cannot calibrate against a missing/nonfinite gradient")
    fraction = cfg["train"]["initial_first_order_gradient_fraction"]
    weights = LossWeights(
        0,
        fraction * 0.5 * averages["zero"] / averages["fit1"],
        fraction * 0.5 * averages["zero"] / averages["nd1"],
    )
    return (
        weights,
        dict(
            raw_encoder_gradient_norm=norms,
            mean_raw_encoder_gradient_norm=averages,
            gradient_cosines=cosines,
            fixed_weights=dict(fit1=weights.fit1, nd1=weights.nd1),
            initial_gradient_fraction_per_term=fraction / 2,
            global_statistical_batch=cfg["train"]["batch_size"],
            distributed_world_size=ddp.size(),
            scope="Fixed TRAIN-only calibration of first-order weights from encoder gradient norms.",
        ),
    )


def reconcile_metrics(directory, committed_step):
    """Retain metric records through the committed checkpoint."""
    path = metrics_path(directory)
    if not path.exists():
        if committed_step:
            raise ValueError("Checkpoint metrics are missing")
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if row["step"] <= committed_step:
            kept.append((row["step"], line))
    if [step for step, _ in kept] != list(range(1, committed_step + 1)):
        raise ValueError("Committed metric sequence is not contiguous")
    temp = path.with_suffix(".tmp")
    temp.write_text("".join((line + "\n" for _, line in kept)), encoding="utf-8")
    temp.replace(path)


def validate_model_interfaces(
    model, head, R, cfg, device, *, dataset_class=LeJEPAData, collate_fn=collate_post
):
    """Validate model outputs and global-batch gradient calculations."""
    prior_tf32 = (
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        data = dataset_class(cfg, "train")
        batch = collate_fn([data[i] for i in range(4)])
        reference_encoder, _ = load_pretrained(cfg, device, sdpa=False)
        b = batch.world.select(slice(0, 2)).to(device)
        with torch.no_grad():
            rgb = linear_to_srgb(b.o0 * 0.25 + 0.5)
            original = reference_encoder.backbone(
                (rgb - reference_encoder.input_mean) / reference_encoder.input_std
            )
            expected_cls = original["latent"]
            expected_z = reference_encoder.backbone.cva_module_proj(expected_cls)
            actual_cls = model.cls_embeddings(rgb)
            actual_z = model.zero_embeddings(rgb)
            actual_patch = model.backbone.norm(model(b.o0))
            if model.carrier_layer == len(model.backbone.blocks):
                expected_patch = original["patch_latent"]
            else:
                tokens = reference_encoder.backbone.prepare_tokens_with_masks(
                    (rgb - reference_encoder.input_mean) / reference_encoder.input_std
                )
                for block in reference_encoder.backbone.blocks[: model.carrier_layer]:
                    tokens = block(tokens)
                expected_patch = reference_encoder.backbone.norm(tokens[:, 1:])
            errors = {
                key: float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
                for key, actual, expected in [
                    ("CLS", actual_cls, expected_cls),
                    ("projector", actual_z, expected_z),
                    ("normalized_patch", actual_patch, expected_patch),
                ]
            }
            if max(errors.values()) > 0.0001:
                raise ValueError("Fused and reference pretrained interfaces disagree")
        del reference_encoder, original, b
        model.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        small_cfg = copy.deepcopy(cfg)
        small_cfg["train"].update(bf16=False, micro_batch_size=1, verify_cache=True)
        zero = zero_order_objective(cfg, device)
        weights = LossWeights(0, 1.0, 1.0)
        z = image_views(model, batch.views, slice(0, 4), cfg["views"]["global"], device)
        total, _ = zero(z, cfg["views"]["global"], 177)
        value = float(total.detach())
        total.backward()
        for world in batch.worlds:
            terms = first_order_terms(model, head, R, world.to(device))
            first = (terms["fit1"] + terms["nd1"]) / len(batch.worlds)
            value += float(first.detach())
            first.backward()
        params = list(model.parameters()) + list(head.parameters())
        expected = gradient_vector(params)
        del total, terms, first, z
        model.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        observed = backward_post(
            batch, model, head, R, zero, weights, small_cfg, device, 177
        )
        actual = gradient_vector(params)
        relative = float((actual - expected).norm() / expected.norm().clamp_min(1e-12))
        cosine = float(torch.nn.functional.cosine_similarity(actual, expected, dim=0))
        if relative > 0.0003 or abs(observed["core"] - value) > 0.0001 * max(
            1.0, abs(value)
        ):
            raise ValueError("Real pretrained full/cached gradient mismatch")
        model.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        return dict(
            native_relative_forward_errors=errors,
            real_originals=4,
            strict_FP32=True,
            full_vs_cached_relative_gradient_L2=relative,
            gradient_cosine=cosine,
            full_core=value,
            cached_core=observed["core"],
            both_endpoint_gradients=True,
            projector_strictly_loaded=True,
            all_view_center_differentiable=True,
            matched_worlds_per_original=len(batch.worlds),
            first_order_averaged=True,
        )
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = prior_tf32


def update_R(
    model,
    head,
    weights,
    cfg,
    train,
    device,
    previous,
    *,
    batches=None,
    feature_seed=True,
):
    started = time.perf_counter()
    statistics = collect_relation_moments(
        ddp.unwrap(model),
        (
            batches
            if batches is not None
            else calibration_loader(
                train, cfg, device, rank=ddp.rank(), world_size=ddp.size()
            )
        ),
        model.patch_hw,
        quadrature="endpoint",
        micro_batch_size=cfg["train"].get(
            "relation_micro_batch_size", cfg["train"]["micro_batch_size"]
        ),
        bf16=False,
        device=device,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    collected = time.perf_counter()
    if ddp.active():
        ddp.reduce_moments(statistics)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    reduced = time.perf_counter()
    result = (
        ddp.solve_R(
            statistics,
            head,
            weights,
            previous,
            cfg["relation"]["joint_steps"],
            **{} if feature_seed else dict(feature_seed=False),
        )
        if ddp.active()
        else solve_joint_relations(
            statistics,
            head,
            weights,
            steps=cfg["relation"]["joint_steps"],
            previous=previous,
            **{} if feature_seed else dict(feature_seed=False),
        )
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    result[1]["timing_seconds"] = dict(
        collect_worlds_and_current_features=collected - started,
        reduce_moments=reduced - collected,
        joint_solve=time.perf_counter() - reduced,
    )
    result[1]["cached_CPU_worlds_only"] = batches is not None
    return result


def learning_rate_factor(cfg, step):
    """Evaluate the shared warmup and cosine learning-rate schedule."""
    options = cfg["train"]
    total, warm, t = (options["steps"], options["warmup_steps"], step + 1)
    if step < 0 or not 1 <= warm < total:
        raise ValueError("Invalid learning-rate schedule")
    if t <= warm:
        return t / warm
    progress = min(1.0, (t - warm) / (total - warm))
    return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress))


def training_arms(cfg):
    arms = tuple(cfg["train"].get("variants", DEFAULT_JOINT_ARMS))
    if (
        not arms
        or len(set(arms)) != len(arms)
        or any((arm not in JOINT_ARMS for arm in arms))
    ):
        raise ValueError("Training arms must be distinct supported conditions")
    return arms


def validate_training(cfg):
    if cfg.get("train", {}).get("mode") != "joint":
        raise ValueError("Training requires mode=joint")
    training_arms(cfg)
    options = cfg["train"]
    for key in ("steps", "calibration_every_steps", "checkpoint_every_steps"):
        if (
            not isinstance(options[key], int)
            or isinstance(options[key], bool)
            or options[key] < 1
        ):
            raise ValueError(key + " must be a positive update count")
    if options.get("ramp_steps", 0) != 0:
        raise ValueError("Joint training uses fixed first-order weights")
    if not 1 <= options["warmup_steps"] < options["steps"]:
        raise ValueError("Warmup must be shorter than the full training budget")
    if (
        not 0 < options["head_adaptation_steps"]
        or options["head_adaptation_steps"] % 16
    ):
        raise ValueError(
            "Head adaptation must contain complete 16-update relation cycles"
        )
    nodes = cfg["evaluation"]["nodes"]
    if nodes != sorted(set(nodes)) or nodes[0] != 0 or nodes[-1] != options["steps"]:
        raise ValueError("Evaluation nodes must span the full training budget")
    if any((not isinstance(n, int) or isinstance(n, bool) or n < 0 for n in nodes)):
        raise ValueError("Evaluation nodes must be nonnegative update counts")
    if options["batch_size"] < 2 or options["micro_batch_size"] < 1:
        raise ValueError("Invalid statistical or computation batch size")
    micro = options.get("relation_micro_batch_size", options["micro_batch_size"])
    if not isinstance(micro, int) or isinstance(micro, bool) or micro < 1:
        raise ValueError("Invalid relation microbatch size")
    if not isinstance(options.get("cache_relation_worlds", False), bool):
        raise ValueError("cache_relation_worlds must be a boolean")
    if options["lr"] <= 0 or options["head_lr"] <= 0:
        raise ValueError("Invalid optimizer learning rates")


def loss_weights(base_weights, arm, coefficient=1.0):
    """Set each ablation objective from the shared calibrated weights."""
    if arm not in JOINT_ARMS:
        raise ValueError("Unknown training arm")
    return LossWeights(
        0,
        0.0 if arm == "anchor" else coefficient * base_weights.fit1,
        coefficient * base_weights.nd1,
    )


def training_data_position(cfg, completed, batches_per_epoch):
    if cfg["train"].get("mode") != "joint":
        raise ValueError("Training requires mode=joint")
    if (
        not isinstance(completed, int)
        or isinstance(completed, bool)
        or completed < 0
        or (batches_per_epoch < 1)
    ):
        raise ValueError("Data resume requires a nonnegative update count")
    return divmod(completed, batches_per_epoch)


def make_optimizers(model, head, cfg):
    options = cfg["train"]
    return (
        torch.optim.AdamW(
            model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"]
        ),
        torch.optim.AdamW(head.parameters(), lr=options["head_lr"], weight_decay=0.0),
    )


def capture_rng(device):
    return dict(
        cpu=torch.get_rng_state(),
        cuda=[torch.cuda.get_rng_state(device)] if device.type == "cuda" else [],
    )


def restore_rng(state, device):
    torch.set_rng_state(state["cpu"].cpu())
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"][0].cpu(), device)


def snapshot_parameters(module):
    return {
        name: value.detach().cpu().clone() for name, value in module.named_parameters()
    }


def parameter_change(module, before, *, projector=None):
    squared, reference, maximum = (0.0, 0.0, 0.0)
    for name, value in module.named_parameters():
        if projector is not None and ("cva_module_proj" in name) != projector:
            continue
        previous = before[name]
        diff = value.detach().cpu() - previous
        squared += float(diff.double().square().sum())
        reference += float(previous.double().square().sum())
        maximum = max(maximum, float(diff.abs().max()))
    return dict(
        changed=squared > 0,
        relative_L2=math.sqrt(squared / max(reference, 1e-30)),
        max_absolute=maximum,
    )


def frozen_head_update(batch, model, head, R, weights, optimizer, cfg, device):
    """Update q under the first-order outcome objective with E fixed."""
    if any((p.requires_grad for p in model.parameters())):
        raise ValueError("q adaptation requires a fully frozen encoder/projector")
    optimizer.zero_grad(set_to_none=True)
    worlds = batch.worlds if hasattr(batch, "worlds") else (batch,)
    if worlds[0].split != "train":
        raise ValueError("q adaptation requires TRAIN originals")
    count = len(worlds[0].image_ids)
    global_count = preparation_batch_count(
        batch, cfg, require_configured_batch=ddp.active()
    )
    size = cfg["train"]["micro_batch_size"]
    totals = dict(fit1=0.0, nd1=0.0)
    for world in worlds:
        if world.image_ids != worlds[0].image_ids or world.split != worlds[0].split:
            raise ValueError(
                "q adaptation worlds must preserve ordered independent originals"
            )
        for start in range(0, count, size):
            b = world.select(slice(start, min(start + size, count))).to(device)
            terms = first_order_terms(model, head, R, b)
            fraction = len(b.image_ids) / (global_count * len(worlds))
            loss = fraction * weights.nd1 * terms["nd1"]
            if not ddp.active() and (not torch.isfinite(loss)):
                raise FloatingPointError("Nonfinite frozen q adaptation")
            loss.backward()
            for name, value in terms.items():
                totals[name] += fraction * float(value.detach())
    sum_preparation_gradients(head.parameters())
    if ddp.active():
        values = torch.tensor(
            [totals["fit1"], totals["nd1"]], device=device, dtype=torch.float64
        )
        torch.distributed.all_reduce(values)
        totals.update(fit1=float(values[0]), nd1=float(values[1]))
    norm = torch.nn.utils.clip_grad_norm_(
        head.parameters(), cfg["train"]["gradient_clip"], error_if_nonfinite=True
    )
    optimizer.step()
    if any((p.grad is not None for p in model.parameters())):
        raise ValueError("Frozen encoder received a q-adaptation gradient")
    totals["q_gradient_norm_before_clip"] = float(norm)
    return totals


def joint_cycle(
    batch,
    model,
    head,
    R,
    zero,
    base_weights,
    cfg,
    device,
    arm,
    completed,
    model_optimizer,
    head_optimizer,
    *,
    audit=False,
):
    """Perform one joint encoder and readout update."""
    if cfg["train"].get("mode") != "joint":
        raise ValueError("Training requires mode=joint")
    if arm not in JOINT_ARMS or completed < 0:
        raise ValueError("Unknown joint arm or update boundary")
    coefficient = 0.0 if arm == "zero" else 1.0
    head_optimizer.zero_grad(set_to_none=True)
    before_model = snapshot_parameters(model) if audit else None
    before_head = snapshot_parameters(head) if audit else None
    rows = []
    model_optimizer.zero_grad(set_to_none=True)
    factor = learning_rate_factor(cfg, completed)
    for group in model_optimizer.param_groups:
        group["lr"] = cfg["train"]["lr"] * factor
    weights = loss_weights(base_weights, arm, coefficient)
    base_gradient = []
    params = encoder_parameters(model)

    def capture_zero():
        base_gradient.append(gradient_vector(params))

    if getattr(model, "distributed", False):
        values = ddp.backward_distributed(
            batch, model, head, R, zero, weights, cfg, device, completed, audit=audit
        )
    else:
        values = backward_post(
            batch,
            model,
            head,
            R,
            zero,
            weights,
            cfg,
            device,
            completed,
            after_zero=capture_zero if audit else None,
        )
    if audit and (not getattr(model, "distributed", False)):
        g0 = base_gradient.pop()
        g1 = gradient_vector(params) - g0
        values["encoder_zero_gradient_norm"] = float(g0.norm())
        values["encoder_weighted_first_gradient_norm"] = float(g1.norm())
        values["encoder_first_to_zero_gradient_ratio"] = float(
            g1.norm() / g0.norm().clamp_min(1e-30)
        )
        values["encoder_zero_first_gradient_cosine"] = (
            float(torch.nn.functional.cosine_similarity(g0, g1, dim=0))
            if coefficient
            else None
        )
        del g0, g1
    norm = torch.nn.utils.clip_grad_norm_(
        model.parameters(), cfg["train"]["gradient_clip"], error_if_nonfinite=True
    )
    model_optimizer.step()
    q_norm = None
    q_update = arm != "zero"
    if q_update:
        q_norm = float(
            torch.nn.utils.clip_grad_norm_(
                head.parameters(),
                cfg["train"]["gradient_clip"],
                error_if_nonfinite=True,
            )
        )
        for group in head_optimizer.param_groups:
            group["lr"] = cfg["train"]["head_lr"] * factor
        head_optimizer.step()
    if arm == "zero" and any((p.grad is not None for p in head.parameters())):
        raise ValueError("Zero-only control must not train q")
    ids = sum(ddp.objects(list(batch.world.image_ids)), [])
    counts = (
        torch.bincount(
            torch.cat([world.g.cpu() for world in batch.worlds]), minlength=4
        ).to(device)
        if coefficient
        else torch.zeros(4, device=device, dtype=torch.long)
    )
    if coefficient and ddp.active():
        torch.distributed.all_reduce(counts)
    values.update(
        step=completed + 1,
        cycle=completed + 1,
        phase="J",
        variant=arm,
        ramp=1.0,
        first_order_coefficient=coefficient,
        first_terms_evaluated=bool(coefficient),
        fit1_optimized=bool(weights.fit1),
        nd1_optimized=bool(weights.nd1),
        fit1_weight=weights.fit1,
        nd1_weight=weights.nd1,
        weight_semantics="effective_weights_include_first_order_coefficient",
        lr=cfg["train"]["lr"] * factor,
        q_lr=head_optimizer.param_groups[0]["lr"],
        model_gradient_norm_before_clip=float(norm),
        q_gradient_norm_before_clip=q_norm,
        q_optimizer_updated=q_update,
        intervention_examples_per_original=4
        * cfg.get("data", {}).get("intervention_contexts", 0)
        or len(batch.worlds),
        controlled_worlds_materialized=not isinstance(batch.world, Originals),
        first_order_examples_evaluated=(
            len(ids) * len(batch.worlds) if coefficient else 0
        ),
        first_order_aggregation="mean over matched worlds, then distinct originals",
        first_order_primitive_counts=counts.tolist() if coefficient else [0] * 4,
        original_batch_sha256=hashlib.sha256("\n".join(ids).encode()).hexdigest(),
    )
    if audit:
        values["parameter_changes_since_pair_start"] = dict(
            encoder=parameter_change(model, before_model, projector=False),
            projector=parameter_change(model, before_model, projector=True),
            q=parameter_change(head, before_head),
        )
        changes = values["parameter_changes_since_pair_start"]
        if not changes["encoder"]["changed"] or not changes["projector"]["changed"]:
            raise ValueError("Trainable E/projector failed to update")
        if changes["q"]["changed"] != q_update:
            raise ValueError("q update timing does not match the training cycle")
    if not all(
        (
            math.isfinite(values[key])
            for key in ("zero", "fit0", "nd0", "fit1", "nd1", "core")
        )
    ):
        raise FloatingPointError("Nonfinite pair metrics")
    rows.append(values)
    return rows


def make_checkpoint(
    model, head, R, optimizers, current, arm, cfg, setup, record, device
):
    if not isinstance(current, int) or isinstance(current, bool) or current < 0:
        raise ValueError("Checkpoint step must be a nonnegative integer")
    return dict(
        model=model.state_dict(),
        head=head.state_dict(),
        relations=R,
        model_optimizer=optimizers[0].state_dict(),
        head_optimizer=optimizers[1].state_dict(),
        rng=capture_rng(device),
        rng_by_rank=ddp.gather_rng(device),
        distributed_world_size=ddp.size(),
        step=current,
        variant=arm,
        config=cfg,
        source_hashes=setup["source_hashes"],
        pretrained_sha256=setup["pretrained_sha256"],
        first_order_coefficient_mass=record["first_order_coefficient_mass"],
        q_main_updates=record["q_main_updates"],
        complete_pair=False,
        complete_cycle=True,
        cycle_length=1,
        committed_record=copy.deepcopy(dict(record, step=current)),
        training_complete=current == cfg["train"]["steps"],
    )


def evaluate_matched_node(cfg, root, report, goal):
    """Evaluate all configured arms on matched worlds and views."""
    return ddp.leader_call(_evaluate_matched_node, cfg, root, report, goal)


def _evaluate_matched_node(cfg, root, report, goal):
    arms = training_arms(cfg)
    final_phase = "J"
    if any(
        (
            arm not in report["variants"] or report["variants"][arm]["step"] < goal
            for arm in arms
        )
    ):
        return None
    histories, all_histories = ({}, {})
    for arm in arms:
        rows = [
            json.loads(line)
            for line in metrics_path(root / arm)
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        all_histories[arm] = [r for r in rows if r["step"] <= goal]
        histories[arm] = [r for r in all_histories[arm] if r["phase"] == final_phase]
    reference = histories[arms[0]]
    if any((len(h) != goal for h in histories.values())):
        raise ValueError("Matched arms have different update counts")
    for arm in arms[1:]:
        for x, y in zip(reference, histories[arm]):
            for key in ("original_batch_sha256", "controlled_world_and_views_sha256"):
                if x.get(key) != y.get(key):
                    raise ValueError(
                        "Matched arms received different original/world/view sequences"
                    )
    mass = {
        arm: sum((r["first_order_coefficient"] for r in h))
        for arm, h in histories.items()
    }
    updates = {
        arm: sum((int(r["q_optimizer_updated"]) for r in h))
        for arm, h in histories.items()
    }
    check = dict(
        backbone_updates_each=goal,
        data_batches_each=goal,
        training_mode=cfg.get("train", {}).get("mode", "joint"),
        matched=True,
        comparison_arm_count=len(arms),
        within_run_comparison=len(arms) > 1,
        original_sequences_match_all_pairs=True,
        controlled_worlds_and_views_match_at_audited_pairs=True,
        first_order_coefficient_mass_by_arm=mass,
        q_main_updates_by_arm=updates,
    )
    report.setdefault("paired_budget_checks", {})[str(goal)] = check
    if all((str(goal) in report["variants"][arm].get("nodes", {}) for arm in arms)):
        from worldrep.experiments.internal.representation.monitoring import (
            summarize_matched_node,
        )
        from worldrep.experiments.internal.representation.monitoring import (
            summarize_training_epoch,
        )

        per_epoch = cfg.get("budget", {}).get("backbone_updates_per_epoch")
        if per_epoch:
            previous = report.get("training_monitor", {}).get(str(goal - per_epoch), {})
            report.setdefault("training_monitor", {})[str(goal)] = dict(
                step=goal,
                epoch=goal / per_epoch,
                arms={
                    arm: summarize_training_epoch(
                        all_histories[arm], cfg, goal, previous.get("arms", {}).get(arm)
                    )
                    for arm in arms
                },
            )
        report.setdefault("science_monitor", {})[str(goal)] = summarize_matched_node(
            report, cfg, goal
        )
        if cfg.get("common_initialization"):
            from worldrep.experiments.internal.representation.ablation import (
                match_reference,
            )

            match_reference(cfg, root, report, goal)
    return check


def run_posttraining(cfg, device, resume=False, steps=0, *, evaluation_fn=None):
    validate_training(cfg)
    if evaluation_fn is None:
        from worldrep.experiments.internal.representation.evaluation import evaluate

        evaluation_fn = evaluate
    inspect_node = evaluation_fn
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("--steps must be a nonnegative update count")
    affinity = configure_cpu_affinity(cfg)
    torch.set_num_threads(4)
    root = local_path(cfg["output"])
    selected_arms = training_arms(cfg)
    report_path = root / "checks.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    setup = torch.load(root / "setup.pt", map_location="cpu", weights_only=True)
    if not setup.get("staged_ready") or "adapted" not in report.get("nodes", {}):
        raise ValueError("Common frozen adaptation/initial evaluation is incomplete")
    if setup["config"] != cfg or setup["source_hashes"] != source_hashes():
        raise ValueError(
            "Prepare the shared initialization again after changing source or configuration"
        )
    prepared_world_size = setup.get("preparation_world_size", 1)
    if prepared_world_size > 1 and prepared_world_size != ddp.size():
        raise ValueError("Training must preserve the multi-GPU preparation world size")
    if not resume and any(
        ((root / name / "checkpoint.pt").exists() for name in selected_arms)
    ):
        raise ValueError("Checkpoint exists; use --resume")
    report.update(
        status="running",
        phase="training",
        pid=os.getpid(),
        updated_utc=utc(),
        performance_cpu_affinity_mask=affinity,
        distributed=dict(
            world_size=ddp.size(),
            backend=torch.distributed.get_backend() if ddp.active() else "single",
            global_statistical_batch=cfg["train"]["batch_size"],
            SIGReg="global projector batch before gradient replay",
            device_total_memory_GiB_by_rank=ddp.objects(
                torch.cuda.get_device_properties(device).total_memory / 2**30
                if device.type == "cuda"
                else None
            ),
        ),
        worker_process_tree_contained=contain_worker_processes(),
    )
    report.pop("error", None)
    report.setdefault("training_started_utc", utc())
    write_json(report_path, report)
    used = 0
    total = cfg["train"]["steps"]
    options = cfg["train"]
    try:
        for goal in cfg["evaluation"]["nodes"][1:]:
            for arm in selected_arms:
                directory = root / arm
                directory.mkdir(exist_ok=True)
                checkpoint = directory / "checkpoint.pt"
                saved = (
                    torch.load(checkpoint, map_location="cpu", weights_only=True)
                    if checkpoint.exists()
                    else None
                )
                current = saved["step"] if saved else 0
                if saved and (
                    saved["config"] != cfg
                    or saved["source_hashes"] != setup["source_hashes"]
                    or (not saved.get("complete_cycle"))
                    or (saved.get("cycle_length") != 1)
                    or not isinstance(current, int)
                    or isinstance(current, bool)
                    or current < 0
                ):
                    raise ValueError(
                        "Saved training protocol or update boundary changed"
                    )
                record = report["variants"][arm]
                if saved:
                    committed = saved.get("committed_record")
                    if committed is None or committed.get("step") != current:
                        raise ValueError(
                            "Checkpoint is missing its committed evaluation record"
                        )
                    record.clear()
                    record.update(copy.deepcopy(committed))
                ddp.leader_call(reconcile_metrics, directory, current)
                if current >= goal:
                    record.update(
                        step=current,
                        status="completed" if current == total else "checkpointed",
                    )
                    continue
                torch.manual_seed(cfg["seed"])
                model, _ = load_pretrained(cfg, device)
                model.load_state_dict((saved or setup)["model"])
                model.train()
                head = OutcomeHead(model.channels).to(device)
                head.load_state_dict((saved or setup)["head"])
                head.train()
                R = (saved or setup)["relations"].to(device)
                model, head = ddp.wrap(model, head, device)
                weights = loss_weights(LossWeights(**setup["weights"]), arm)
                optimizers = make_optimizers(model, head, cfg)
                if saved:
                    optimizers[0].load_state_dict(
                        copy.deepcopy(saved["model_optimizer"])
                    )
                    optimizers[1].load_state_dict(
                        copy.deepcopy(saved["head_optimizer"])
                    )
                else:
                    optimizers[1].load_state_dict(
                        copy.deepcopy(setup["head_optimizer"])
                    )
                record["nodes"] = {
                    key: value
                    for key, value in record["nodes"].items()
                    if int(key) <= current
                }
                record.update(
                    step=current,
                    status="running",
                    first_order_coefficient_mass=(
                        saved["first_order_coefficient_mass"] if saved else 0.0
                    ),
                    q_main_updates=saved["q_main_updates"] if saved else 0,
                )
                zero = zero_order_objective(cfg, device)
                dataset = (ZeroOrderData if arm == "zero" else LeJEPAData)(cfg, "train")
                train = dataset.worlds
                batches = len(dataset) // options["batch_size"]
                if not batches:
                    raise ValueError("No complete original-level statistical batch")
                restore_training_rng(saved, setup, device)
                del saved
                report.update(active_variant=arm, active_goal=goal)
                while current < goal:
                    epoch, offset = training_data_position(cfg, current, batches)
                    dataset.set_epoch(epoch)
                    relation_data = (
                        RepeatedCalibration(
                            train, cfg, device, rank=ddp.rank(), world_size=ddp.size()
                        )
                        if options.get("cache_relation_worlds", False)
                        else None
                    )
                    batch_limit = min(goal - current, batches - offset)
                    if steps:
                        batch_limit = min(batch_limit, steps - used)
                    iterator_end = current + batch_limit
                    iterator = iter(
                        training_loader(
                            dataset,
                            cfg,
                            device,
                            epoch,
                            offset,
                            rank=ddp.rank(),
                            world_size=ddp.size(),
                            max_batches=batch_limit,
                        )
                    )
                    waiting = time.perf_counter()
                    try:
                        while current < goal:
                            try:
                                batch = next(iterator)
                            except StopIteration:
                                break
                            started = time.perf_counter()
                            data_wait = started - waiting
                            if device.type == "cuda":
                                torch.cuda.reset_peak_memory_stats(device)
                            audit = current == 0 or current + 1 == goal
                            if audit:
                                from worldrep.experiments.internal.representation.identity import (
                                    batch_digest,
                                )

                                audited = materialize_observations(batch, dataset)
                                data_digest = batch_digest(audited)
                                del audited
                            if options.get("stage_on_gpu"):
                                batch = batch.to(device, non_blocking=True)
                            rows = joint_cycle(
                                batch,
                                model,
                                head,
                                R,
                                zero,
                                weights,
                                cfg,
                                device,
                                arm,
                                current,
                                *optimizers,
                                audit=audit,
                            )
                            current += 1
                            used += 1
                            elapsed = time.perf_counter() - started
                            record["first_order_coefficient_mass"] += sum(
                                (row["first_order_coefficient"] for row in rows)
                            )
                            record["q_main_updates"] += int(arm != "zero")
                            for row in rows:
                                if audit:
                                    row["controlled_world_and_views_sha256"] = (
                                        data_digest
                                    )
                                row.update(
                                    seconds_per_pair=elapsed,
                                    seconds_per_batch=elapsed,
                                    seconds_per_update=elapsed,
                                    data_wait_seconds=data_wait,
                                    epoch=epoch,
                                    original_batch_index=(current - 1) % batches,
                                    distinct_originals_in_pair=cfg["train"][
                                        "batch_size"
                                    ],
                                )
                                if device.type == "cuda":
                                    row.update(
                                        gpu_allocated_GiB=torch.cuda.memory_allocated(
                                            device
                                        )
                                        / 2**30,
                                        gpu_reserved_GiB=torch.cuda.memory_reserved(
                                            device
                                        )
                                        / 2**30,
                                        gpu_peak_allocated_GiB=torch.cuda.max_memory_allocated(
                                            device
                                        )
                                        / 2**30,
                                    )
                            record.update(
                                step=current, last=rows[-1], updated_utc=utc()
                            )
                            rows[-1].update(
                                R_update_seconds_on_pair=0.0,
                                evaluation_seconds_on_pair=0.0,
                            )
                            if audit:
                                record["last_gradient_audit"] = copy.deepcopy(rows[-1])
                            if audit and current == 1:
                                record["first_pair_semantic_check"] = rows
                                record["first_cycle_semantic_check"] = rows
                            del batch
                            if (
                                current % options["calibration_every_steps"] == 0
                                or current == total
                            ):
                                r_started = time.perf_counter()
                                report.update(
                                    phase="relation_update", updated_utc=utc()
                                )
                                write_json(report_path, report)
                                kwargs = (
                                    dict(batches=relation_data)
                                    if relation_data is not None
                                    else {}
                                )
                                if arm == "anchor":
                                    kwargs["feature_seed"] = False
                                R, rinfo = update_R(
                                    model,
                                    head,
                                    weights,
                                    cfg,
                                    train,
                                    device,
                                    R,
                                    **kwargs,
                                )
                                record["last_R_update"] = rinfo
                                record["last_R_update_seconds"] = (
                                    time.perf_counter() - r_started
                                )
                                rows[-1]["R_update_seconds_on_pair"] = record[
                                    "last_R_update_seconds"
                                ]
                                record["last_R_update_step"] = current
                                report["phase"] = "training"
                            if current in cfg["evaluation"]["nodes"]:
                                report.update(phase="evaluation", updated_utc=utc())
                                write_json(report_path, report)
                                evaluation_started = time.perf_counter()
                                record["nodes"][str(current)] = ddp.leader_call(
                                    inspect_node,
                                    ddp.unwrap(model),
                                    ddp.unwrap(head),
                                    R,
                                    weights,
                                    cfg,
                                    device,
                                    detailed=True,
                                )
                                record["last_evaluation_seconds"] = (
                                    time.perf_counter() - evaluation_started
                                )
                                record["last_evaluation_step"] = current
                                rows[-1]["evaluation_seconds_on_pair"] = record[
                                    "last_evaluation_seconds"
                                ]
                                node = record["nodes"][str(current)]
                                report["phase"] = "training"
                                if ddp.leader():
                                    print(
                                        "Node",
                                        json.dumps(
                                            dict(
                                                variant=arm,
                                                step=current,
                                                projector_rank=node["spectra"][
                                                    "projector"
                                                ]["effective_rank"],
                                                frozen_category=node["frozen_category"][
                                                    "accuracy"
                                                ],
                                                coefficient_mass=record[
                                                    "first_order_coefficient_mass"
                                                ],
                                                evaluation_seconds=record[
                                                    "last_evaluation_seconds"
                                                ],
                                            ),
                                            ensure_ascii=False,
                                        ),
                                        flush=True,
                                    )
                            if device.type == "cuda":
                                memory_by_rank = ddp.objects(
                                    dict(
                                        allocated=torch.cuda.memory_allocated(device)
                                        / 2**30,
                                        reserved=torch.cuda.memory_reserved(device)
                                        / 2**30,
                                        peak=torch.cuda.max_memory_allocated(device)
                                        / 2**30,
                                    )
                                )
                                for row in rows:
                                    row.update(
                                        gpu_peak_allocated_GiB=memory_by_rank[
                                            ddp.rank()
                                        ]["peak"],
                                        gpu_allocated_GiB_by_rank=[
                                            m["allocated"] for m in memory_by_rank
                                        ],
                                        gpu_reserved_GiB_by_rank=[
                                            m["reserved"] for m in memory_by_rank
                                        ],
                                        gpu_peak_allocated_GiB_by_rank=[
                                            m["peak"] for m in memory_by_rank
                                        ],
                                    )
                            if ddp.leader():
                                log_path = metrics_path(directory)
                                log_path.parent.mkdir(parents=True, exist_ok=True)
                                with log_path.open("a", encoding="utf-8") as stream:
                                    for row in rows:
                                        stream.write(
                                            json.dumps(row, ensure_ascii=False) + "\n"
                                        )
                            stop = bool(steps and used >= steps)
                            if (
                                current % options["checkpoint_every_steps"] == 0
                                or current == goal
                                or stop
                            ):
                                write_tensor(
                                    checkpoint,
                                    make_checkpoint(
                                        model,
                                        head,
                                        R,
                                        optimizers,
                                        current,
                                        arm,
                                        cfg,
                                        setup,
                                        record,
                                        device,
                                    ),
                                )
                            report["updated_utc"] = utc()
                            write_json(report_path, report)
                            if ddp.leader() and (current == 1 or current % 16 == 0):
                                print(
                                    json.dumps(rows[-1], ensure_ascii=False), flush=True
                                )
                            if stop:
                                record["status"] = (
                                    "completed" if current == total else "checkpointed"
                                )
                                evaluate_matched_node(cfg, root, report, goal)
                                report.update(
                                    status="checkpointed",
                                    phase="paused_at_checkpoint",
                                    updated_utc=utc(),
                                )
                                write_json(report_path, report)
                                return report
                            waiting = time.perf_counter()
                    finally:
                        try:
                            if (
                                current == iterator_end
                                and next(iterator, None) is not None
                            ):
                                raise ValueError(
                                    "Training loader exceeded its complete-pair budget"
                                )
                        finally:
                            try:
                                close_iterator(iterator)
                            finally:
                                if relation_data is not None:
                                    relation_data.close()
                        del iterator
                record["status"] = "completed" if current == total else "checkpointed"
                del model, head, optimizers, zero, dataset, train, R
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                write_json(report_path, report)
            evaluate_matched_node(cfg, root, report, goal)
            write_json(report_path, report)
        report.update(
            status="completed",
            phase="done",
            active_variant=None,
            active_goal=None,
            updated_utc=utc(),
        )
        write_json(report_path, report)
    except BaseException:
        report.update(status="failed", error=traceback.format_exc(), updated_utc=utc())
        write_json(report_path, report)
        raise
    return report


def validate(cfg):
    validate_training(cfg)
    if (
        cfg["protocol"].get("family") != "rotation-mirror-v1"
        or "alpha" in cfg["protocol"]
    ):
        raise ValueError(
            "Current protocol explicitly requires mirror and no scale parameter"
        )
    if cfg["relation"]["carrier_layer"] != 6:
        raise ValueError("This prespecified experiment uses carrier block6")
    variants = cfg["train"]["variants"]
    if variants not in (["joint", "zero"], ["joint", "anchor", "zero"], ["anchor"]):
        raise ValueError(
            "Joint training requires joint/zero, all three arms, or independent anchor"
        )
    if (
        cfg["relation"].get("quadrature") != "endpoint"
        or cfg["relation"].get("optimizer") != "joint"
    ):
        raise ValueError(
            "This implementation requires endpoint quadrature and the joint orthogonal R optimizer"
        )
    contexts = 1
    if cfg["data"].get("intervention_contexts") != contexts:
        raise ValueError(
            f"This experiment requires {contexts} starting worlds per original"
        )
    p = cfg["protocol"]
    if list(p["mean"]) != [0.5] * 3 or list(p["std"]) != [0.25] * 3:
        raise ValueError(
            "The linear-RGB carrier interface requires mean=.5 and std=.25"
        )
    if list(p["image_hw"]) != [224, 224] or p["patch_size"] != 16:
        raise ValueError(
            "The pretrained carrier requires 224x224 worlds and patch size 16"
        )


def validate_intervention_geometry(cfg, root):
    """Validate rendered endpoints and action-frame transport."""
    data = ControlledImageNet(cfg, "dev")
    p = data.protocol
    if not isinstance(p, RigidProtocol):
        raise ValueError("Data validation requires the declared protocol")
    chosen = choose_indices(data, 3, cfg["seed"] + 1709)
    labels = [
        "start",
        "pan action",
        "ROT 90",
        "MIRROR",
        "BRIGHTNESS",
        "CONTRAST",
        "MIRROR twice",
        "M R M = R3",
    ]
    tile, bar = (160, 23)
    sheet = Image.new(
        "RGB", (len(labels) * tile, len(chosen) * (tile + bar)), (20, 20, 20)
    )
    draw = ImageDraw.Draw(sheet)
    errors = []

    def show(pixels):
        linear = pixels[0].float() * 0.25 + 0.5
        return Image.fromarray(
            (linear_to_srgb(linear).clamp(0, 1).permute(1, 2, 0).numpy() * 255)
            .round()
            .astype("uint8")
        ).resize((tile, tile))

    for row, index in enumerate(chosen):
        image, s, action, _, boxes = data.world(index)
        source, y0 = render(image, s, p, boxes)
        pan, _ = render(image, s.act(action), p, boxes)
        views = [source, pan]
        batches = {}
        for g in P:
            b = data.make(index, g)
            batches[g] = b
            views.append(b.og)
        twice = apply_word(s, (P.MIRROR,) * 2, p)
        mr = apply_word(s, (P.MIRROR, P.ROT, P.MIRROR), p)
        r3 = apply_word(s, (P.ROT,) * 3, p)
        twice_image, _ = render(image, twice, p, boxes)
        mr_image, _ = render(image, mr, p, boxes)
        r3_image, _ = render(image, r3, p, boxes)
        views.extend((twice_image, mr_image))
        mirror = batches[P.MIRROR]
        a_m = transport_action(action, P.MIRROR, p)
        left = apply_word(s.act(action), (P.MIRROR,), p)
        right = s.intervene(P.MIRROR, p).act(a_m)
        l, _ = render(image, left, p, boxes)
        r, _ = render(image, right, p, boxes)
        rgb_reference = warp(y0, mirror.intervention_query.mapping, p.patch_hw)
        record = dict(
            id=data.records[index]["id"],
            mirror_pixel_max_error=float((mirror.og - source.flip(-1)).abs().max()),
            mirror_RGB_box_max_error=float(
                (rgb_reference - mirror.outcomeg).abs().max()
            ),
            mirror_twice_pixel_max_error=float((twice_image - source).abs().max()),
            M_R_M_vs_R3_pixel_max_error=float((mr_image - r3_image).abs().max()),
            action=action[0].tolist(),
            transported_mirror_action=a_m[0].tolist(),
            action_frame_commutation_pixel_max_error=float((l - r).abs().max()),
            mirror_visible_patches=int(mirror.intervention_query.mapping.valid.sum()),
        )
        if max((record[k] for k in record if k.endswith("max_error"))) > 0.0005:
            raise ValueError("Real mirror physics audit failed: " + str(record))
        errors.append(record)
        for col, (label, pixels) in enumerate(zip(labels, views)):
            sheet.paste(show(pixels), (col * tile, row * (tile + bar) + bar))
            draw.text((col * tile + 3, row * (tile + bar) + 4), label, fill="white")
    sheet.save(root / "data.png")
    pixels = hashlib.sha256(sheet.tobytes()).hexdigest()
    return dict(
        protocol_family="rotation-mirror-v1",
        primitive_slots={g.name: int(g) for g in P},
        geometry="same center and footprint; mirror reverses x; no scale or padding",
        original_ids=[x["id"] for x in errors],
        real_original_checks=errors,
        image="data.png",
        pixel_sha256=pixels,
        image_sha256=hashlib.sha256((root / "data.png").read_bytes()).hexdigest(),
        action_scope="Analytic 2D-pan transport check with a^mirror=(-ax,ay).",
    )


def prepare(cfg, device):
    from worldrep.experiments.internal.representation.evaluation import evaluate
    from worldrep.experiments.internal.representation.evaluation import extract
    from worldrep.experiments.internal.representation.evaluation import gather_extracted
    from worldrep.experiments.internal.representation.evaluation import moments
    from worldrep.experiments.internal.representation.evaluation import (
        summarize_frozen_features,
    )

    validate(cfg)
    root = local_path(cfg["output"])
    root.mkdir(parents=True, exist_ok=True)
    if (root / "setup.pt").exists():
        raise ValueError("Prepared model already exists")
    path = root / "checks.json"
    torch.manual_seed(cfg["seed"])
    torch.set_num_threads(4)
    from worldrep.data.controlled.loader import configure_cpu_affinity

    configure_cpu_affinity(cfg)
    contain_worker_processes()
    report = dict(
        status="preparing",
        pid=os.getpid(),
        config=cfg,
        started_utc=utc(),
        variants={},
        source_hashes=source_hashes(),
    )
    write_json(path, report)
    try:
        report["data"] = ddp.leader_call(validate_data, cfg)
        physics = ddp.leader_call(validate_intervention_geometry, cfg, root)
        report.update(
            phase="frozen_relation_diagnosis", data_physics=physics, updated_utc=utc()
        )
        write_json(path, report)
        model, manifest = load_pretrained(cfg, device)
        before = model_digest(model)
        if len(set(ddp.objects((before, manifest["sha256"])))) != 1:
            raise ValueError(
                "Preparation ranks loaded different encoder/projector states"
            )
        layer = model.carrier_layer
        train, dev = (ControlledImageNet(cfg, "train"), ControlledImageNet(cfg, "dev"))
        ti = choose_indices(
            train, cfg["rigid_study"]["train_originals"], cfg["seed"] + 704
        )
        di = choose_indices(
            dev, cfg["rigid_study"]["dev_originals"], cfg["seed"] + 1709
        )
        if min(len(ti), len(di)) < ddp.size():
            raise ValueError(
                "Every preparation rank requires a TRAIN and DEV diagnostic original"
            )
        local_a = extract(model, train, ti[ddp.partition(len(ti))], device)
        local_b = extract(model, dev, di[ddp.partition(len(di))], device)
        a, b = (gather_extracted(local_a), gather_extracted(local_b))
        q = ddp.leader_call(
            lambda: readout(
                a[P.ROT]["source"][layer],
                a[P.ROT]["source_truth"],
                a[P.ROT]["boxes"],
                cfg["evaluation"]["probe_ridge"],
            )
        )
        head = head_from_coefficients(q, device)
        statistics = [moments(local_a[g], layer, device) for g in P]
        if ddp.active():
            statistics = ddp.reduce_moments(statistics)
        previous = torch.eye(model.channels, device=device).repeat(len(P), 1, 1)
        solve = ddp.solve_R if ddp.active() else solve_joint_relations
        R, seed_info = solve(
            statistics, head, LossWeights(0, 1, 0), previous=previous, steps=0
        )
        feature_report = ddp.leader_call(
            summarize_frozen_features, a, b, q, R, statistics, layer, cfg, physics
        )
        write_json(root / "diagnostic.json", feature_report)
        a = b = local_a = local_b = None
        if ddp.leader():
            print(
                "Frozen representation protocol",
                json.dumps(
                    {
                        g: v["content"]["content_gain_over_coordinate_percent"]
                        for g, v in feature_report["layers"].items()
                    }
                ),
                flush=True,
            )
        report.update(phase="real_interface_gradient_preflight", updated_utc=utc())
        write_json(path, report)
        semantic = ddp.leader_call(
            validate_model_interfaces, model, head, R, cfg, device
        )
        zero = zero_order_objective(cfg, device)
        dataset = LeJEPAData(cfg, "train")
        report.update(phase="global_gradient_calibration", updated_utc=utc())
        write_json(path, report)
        weights, calibration = calibrate_weights(
            cfg, model, head, R, zero, dataset, device
        )
        report.update(
            phase="frozen_q_adaptation",
            real_semantic_check=semantic,
            gradient_calibration=calibration,
            updated_utc=utc(),
        )
        write_json(path, report)
        R, rinfo = solve(
            statistics, head, weights, steps=cfg["relation"]["joint_steps"], previous=R
        )
        model.eval().requires_grad_(False)
        head.train()
        optimizer = torch.optim.AdamW(
            head.parameters(), lr=cfg["train"]["head_lr"], weight_decay=0.0
        )
        iterator = iter(
            training_loader(
                dataset,
                cfg,
                device,
                0,
                max_batches=cfg["train"]["head_adaptation_steps"],
                rank=ddp.rank(),
                world_size=ddp.size(),
            )
        )
        try:
            for step in range(1, cfg["train"]["head_adaptation_steps"] + 1):
                batch = next(iterator)
                frozen_head_update(
                    batch, model, head, R, weights, optimizer, cfg, device
                )
                if step % 16 == 0:
                    R, rinfo = solve(
                        statistics,
                        head,
                        weights,
                        steps=cfg["relation"]["joint_steps"],
                        previous=R,
                    )
                    report.update(
                        adaptation=dict(step=step, encoder_frozen=True),
                        updated_utc=utc(),
                    )
                    write_json(path, report)
                    if ddp.leader():
                        print("Frozen q adaptation", step, flush=True)
            if next(iterator, None) is not None:
                raise ValueError(
                    "Frozen q adaptation exceeded its declared batch count"
                )
        finally:
            close_iterator(iterator)
        if model_digest(model) != before:
            raise ValueError("Frozen adaptation changed the mature zero state")
        model.requires_grad_(True).train()
        del statistics
        report.update(phase="initial_heldout_evaluation", updated_utc=utc())
        write_json(path, report)
        adapted = ddp.leader_call(evaluate, model, head, R, weights, cfg, device)
        setup = dict(
            model=model.state_dict(),
            head=head.state_dict(),
            relations=R.cpu(),
            head_optimizer=optimizer.state_dict(),
            rng=capture_rng(device),
            rng_by_rank=ddp.gather_rng(device),
            preparation_world_size=ddp.size(),
            staged_ready=True,
            weights=vars(weights),
            config=cfg,
            source_hashes=source_hashes(),
            pretrained_sha256=manifest["sha256"],
        )
        write_tensor(root / "setup.pt", setup)
        report.update(
            status="prepared",
            phase="ready",
            updated_utc=utc(),
            real_semantic_check=semantic,
            gradient_calibration=calibration,
            adaptation=dict(
                encoder_sha256_before=before,
                encoder_sha256_after=model_digest(model),
                encoder_and_projector_bitwise_unchanged=True,
                q_updates=cfg["train"]["head_adaptation_steps"],
                distributed_world_size=ddp.size(),
                gradient_reduction="global original-mean gradients SUM before clipping",
            ),
            recipe=dict(
                arms=cfg["train"]["variants"],
                carrier_layer=6,
                zero="original LeJEPA fit0 and SIGReg on final CLS/projector",
                first="original fit1/nd1 on block6; all four active primitives",
                R=f"joint fit1+nd1 Cayley every{cfg['train']['calibration_every_steps']}; no group projection",
                main_matched_pairs_each=cfg["train"]["steps"]
                * cfg["train"]["batch_size"]
                * cfg["data"]["intervention_contexts"]
                * len(P),
                intervention_contexts_per_original=cfg["data"]["intervention_contexts"],
                intervention_examples_per_original=cfg["data"]["intervention_contexts"]
                * len(P),
                first_order_reduction="mean over intervention examples, then original images",
                training_mode=cfg["train"].get("mode", "joint"),
                auxiliary_action_predictor=False,
                zero_views_unchanged=True,
            ),
            protocol_slots={g.name: int(g) for g in P},
            nodes={"adapted": adapted},
            variants={
                arm: dict(
                    step=0,
                    status="pending",
                    nodes={"0": adapted},
                    first_order_coefficient_mass=0.0,
                    q_main_updates=0,
                )
                for arm in cfg["train"]["variants"]
            },
        )
        write_json(path, report)
        if ddp.leader():
            print(
                "Prepared rigid protocol",
                json.dumps(dict(weights=vars(weights), semantic=semantic)),
                flush=True,
            )
        return report
    except BaseException:
        report.update(status="failed", error=traceback.format_exc(), updated_utc=utc())
        write_json(path, report)
        raise


def train(cfg, device, *, budget=0, resume=True):
    from worldrep.experiments.internal.representation.evaluation import evaluate

    validate(cfg)
    feature_report = json.loads(
        (local_path(cfg["output"]) / "diagnostic.json").read_text(encoding="utf-8")
    )
    if (
        feature_report["config"] != cfg
        or feature_report["source_hashes"] != source_hashes()
    ):
        raise ValueError("Frozen diagnosis code/protocol changed")
    return run_posttraining(
        cfg, device, resume=resume, steps=budget, evaluation_fn=evaluate
    )
