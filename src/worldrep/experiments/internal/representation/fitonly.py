"""Feature-only posttraining from the shared prepared initialization."""

from worldrep.common.provenance import source_hashes
import copy
import hashlib
import json
import math
import os
import time
import traceback
import torch
from worldrep.common.paths import local_path
from worldrep.common.paths import metrics_path
from worldrep.experiments.internal.representation import training
import worldrep.experiments.internal.representation.distributed as ddp
import worldrep.experiments.internal.representation.objectives as objectives
from worldrep.experiments.internal.representation.ablation import import_prepared_setup
from worldrep.experiments.internal.representation.ablation import history
from worldrep.experiments.internal.representation.ablation import matched_controls
from worldrep.methods.vision.objectives import LossWeights
from worldrep.methods.intervention import transport
from worldrep.data.controlled.protocol import warp
from worldrep.methods.vision.objectives import patch_sse
from worldrep.common.io import utc
from worldrep.experiments.internal.representation.distributed import write_json
from worldrep.experiments.internal.representation.distributed import write_tensor
from worldrep.experiments.internal.representation.training import reconcile_metrics
from worldrep.experiments.internal.representation.training import make_optimizers
from worldrep.experiments.internal.representation.objectives import zero_order_objective
from worldrep.experiments.internal.representation.training import restore_training_rng
from worldrep.experiments.internal.representation.training import training_data_position
from worldrep.experiments.internal.representation.training import make_checkpoint
from worldrep.experiments.internal.representation.training import learning_rate_factor
from worldrep.experiments.internal.representation.training import snapshot_parameters
from worldrep.experiments.internal.representation.objectives import encoder_parameters
from worldrep.experiments.internal.representation.objectives import gradient_vector
from worldrep.experiments.internal.representation.training import parameter_change
from worldrep.data.controlled.representation import Originals
from worldrep.data.controlled.representation import ZeroOrderData
from worldrep.data.controlled.representation import LeJEPAData
from worldrep.data.controlled.representation import training_loader
from worldrep.data.controlled.representation import materialize_observations
from worldrep.data.controlled.loader import configure_cpu_affinity
from worldrep.models.vision import load_pretrained
from worldrep.models.readouts import OutcomeHead
from worldrep.experiments.internal.representation.distributed import objects
from worldrep.experiments.internal.representation.distributed import gather_projector
from worldrep.experiments.internal.representation.distributed import size
from contextlib import nullcontext
import torch.distributed as dist
from worldrep.data.controlled.loader import contain_worker_processes
from worldrep.data.controlled.loader import RepeatedCalibration
from worldrep.data.controlled.loader import close_iterator

from functools import partial

ARM = "fitonly"


def fitonly_weights(base, arm=ARM, coefficient=1.0):
    if arm != ARM or not math.isfinite(base.fit1) or base.fit1 <= 0:
        raise ValueError("Fit-only requires its inherited positive fit1 weight")
    return LossWeights(0, coefficient * base.fit1, 0.0)


def feature_terms(model, unused_head, relations, batch):
    """Compute relation-fit terms on matched feature endpoints."""
    source, target = (model(batch.o0), model(batch.og))
    predicted = transport(
        source,
        relations,
        primitive_ids=batch.g,
        spatial=partial(
            warp, mapping=batch.intervention_query.mapping, source_hw=model.patch_hw
        ),
        fp32=True,
    )
    fit = patch_sse(predicted, target, batch.intervention_query.mapping.valid)
    return dict(fit1=fit, nd1=fit.new_zeros(()))


backward_fitonly = partial(objectives.backward_post, first_order_fn=feature_terms)


def backward_fitonly_distributed(
    batch, model, head, R, zero_loss, weights, cfg, device, step, *, audit=False
):
    """Accumulate global zero-order and relation-fit gradients."""
    from worldrep.models.vision import image_views

    first_order_terms = feature_terms
    from worldrep.experiments.internal.representation.objectives import gradient_vector
    from worldrep.experiments.internal.representation.objectives import encoder_parameters
    from worldrep.methods.vision.invariants import require_deterministic_carrier

    require_deterministic_carrier(model)
    valid_worlds = batch.world.split == "train" and all(
        (
            world.image_ids == batch.world.image_ids
            and world.split == batch.world.split
            for world in batch.worlds
        )
    )
    metadata = objects((list(batch.world.image_ids), len(batch.worlds), valid_worlds))
    if (
        not all((item[2] for item in metadata))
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
                    replay.detach(), cached[:, part], rtol=1e-05, atol=1e-05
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
                if weights.fit1 or weights.nd1
                else None
            ),
        )
    totals.update(
        global_statistical_batch=n,
        originals_per_rank=counts,
        distributed_world_size=size(),
    )
    return totals


def validate_fitonly(cfg):
    compatible = copy.deepcopy(cfg)
    compatible["train"]["variants"] = ["joint"]
    training.validate_training(compatible)
    if cfg["train"].get("variants") != [ARM] or cfg["train"]["mode"] != "joint":
        raise ValueError("This entry point trains only one joint-mode fitonly arm")


def procrustes(statistics):
    """Minimize the equal-original relation-fit risk over O(d)."""
    matrices, details = ([], [])
    for item in statistics:
        moment = item.finish()["c"]
        u, singular, vh = torch.linalg.svd(moment.double())
        matrix = u @ vh
        matrices.append(matrix.float())
        details.append(
            dict(
                originals=len(item.ids),
                smallest_singular=float(singular[-1]),
                orthogonality_max_error=float(
                    (
                        matrix.T @ matrix
                        - torch.eye(
                            len(matrix), device=matrix.device, dtype=matrix.dtype
                        )
                    )
                    .abs()
                    .max()
                ),
            )
        )
    return (torch.stack(matrices), details)


def update_fitonly_R(
    model,
    unused_head,
    weights,
    cfg,
    train,
    device,
    previous,
    *,
    batches=None,
    feature_seed=True,
):
    if weights.fit1 <= 0 or weights.nd1 != 0:
        raise ValueError("R must minimize feature fitting only")
    started = time.perf_counter()
    statistics = training.collect_relation_moments(
        ddp.unwrap(model),
        (
            batches
            if batches is not None
            else training.calibration_loader(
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
    if ddp.active():
        ddp.reduce_moments(statistics)
    if ddp.active():
        result, local = (torch.empty_like(previous), {})
        for g, item in enumerate(statistics):
            if g % ddp.size() == ddp.rank():
                value, detail = procrustes([item])
                result[g].copy_(value[0])
                local[g] = detail[0]
        for g in range(len(statistics)):
            torch.distributed.broadcast(result[g], src=g % ddp.size())
        gathered = {g: row for group in ddp.objects(local) for g, row in group.items()}
        details = [gathered[g] for g in range(len(statistics))]
    else:
        result, details = procrustes(statistics)
    return (
        result,
        dict(
            optimizer="feature_only_procrustes",
            partition="train",
            fit1_weight=weights.fit1,
            nd1_weight=0.0,
            head="not used",
            seed_policy="exact_feature_SVD; no inherited joint-R candidate",
            per_primitive=details,
            cached_CPU_worlds_only=batches is not None,
            timing_seconds=dict(total=time.perf_counter() - started),
        ),
    )


def import_common_setup(cfg, world_size=4):
    """Initialize from the common encoder, head, relation and optimizer state."""
    return import_prepared_setup(
        cfg,
        world_size,
        recipe=dict(
            objective="L0 + inherited_lambda_fit1 * Lfit1",
            nd1_weight=0.0,
            q_updated=False,
            R="exact feature-only Procrustes",
            common_initialization_used_nd1=True,
        ),
    )


def match_reference_fitonly(cfg, root, report, goal):
    """Record fit-only measurements and matched control comparisons."""

    def commit():
        record = report["variants"][ARM]
        if record["step"] < goal:
            return
        rows = history(metrics_path(root / ARM), goal)
        if any(
            (
                row.get("q_optimizer_updated") or row.get("nd1_weight") != 0
                for row in rows
            )
        ):
            raise ValueError("Fit-only received an outcome-head update")
        from worldrep.experiments.internal.representation.monitoring import (
            summarize_training_epoch,
        )

        epoch = cfg["budget"]["backbone_updates_per_epoch"]
        previous = (
            report.get("training_monitor", {})
            .get(str(goal - epoch), {})
            .get("arms", {})
            .get(ARM)
        )
        report.setdefault("training_monitor", {})[str(goal)] = dict(
            step=goal,
            epoch=goal / epoch,
            arms={ARM: summarize_training_epoch(rows, cfg, goal, previous)},
        )
        parent, audited = matched_controls(report["common_start"], goal, rows)
        check = dict(
            backbone_updates=goal,
            q_main_updates=0,
            nd1_weight=0.0,
            matched_to_common_parent=parent is not None,
        )
        if parent is not None:
            check["audited_world_view_batches"] = audited
        report.setdefault("paired_budget_checks", {})[str(goal)] = check

    return ddp.leader_call(commit)


def fitonly_cycle(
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
    """Perform one zero-order and relation-fit encoder update."""
    if cfg["train"].get("mode") != "joint":
        raise ValueError("Training requires mode=joint")
    if arm != ARM or completed < 0:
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
    weights = fitonly_weights(base_weights, arm, coefficient)
    base_gradient = []
    params = encoder_parameters(model)

    def capture_zero():
        base_gradient.append(gradient_vector(params))

    if getattr(model, "distributed", False):
        values = backward_fitonly_distributed(
            batch, model, head, R, zero, weights, cfg, device, completed, audit=audit
        )
    else:
        values = backward_fitonly(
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
    q_update = False
    if any((p.grad is not None for p in head.parameters())):
        raise ValueError("Fit-only must never compute q gradients")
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
        q_lr=0.0,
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


def run_fitonly(cfg, device, resume=False, steps=0, *, evaluation_fn=None):
    validate_fitonly(cfg)
    if evaluation_fn is None:
        from worldrep.experiments.internal.representation.evaluation import evaluate

        evaluation_fn = evaluate
    inspect_node = evaluation_fn
    if not isinstance(steps, int) or isinstance(steps, bool) or steps < 0:
        raise ValueError("--steps must be a nonnegative update count")
    affinity = configure_cpu_affinity(cfg)
    torch.set_num_threads(4)
    root = local_path(cfg["output"])
    selected_arms = (ARM,)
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
                head.requires_grad_(False)
                weights = fitonly_weights(LossWeights(**setup["weights"]), arm)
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
                if current == 0 and (not record.get("initial_fitonly_R")):
                    report.update(phase="initial_fitonly_relation", updated_utc=utc())
                    write_json(report_path, report)
                    R, initial_info = update_fitonly_R(
                        model, head, weights, cfg, train, device, R
                    )
                    record["initial_fitonly_R"] = initial_info
                    report.update(phase="initial_fitonly_evaluation", updated_utc=utc())
                    write_json(report_path, report)
                    record["nodes"]["0"] = ddp.leader_call(
                        inspect_node,
                        ddp.unwrap(model),
                        ddp.unwrap(head),
                        R,
                        weights,
                        cfg,
                        device,
                        detailed=True,
                    )
                    report.update(phase="training", updated_utc=utc())
                    write_json(report_path, report)
                restore_training_rng(saved, setup, device)
                if current == 0 and (not checkpoint.exists()):
                    write_tensor(
                        checkpoint,
                        make_checkpoint(
                            model,
                            head,
                            R,
                            optimizers,
                            0,
                            arm,
                            cfg,
                            setup,
                            record,
                            device,
                        ),
                    )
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
                            rows = fitonly_cycle(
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
                            record["q_main_updates"] += sum(
                                (int(row["q_optimizer_updated"]) for row in rows)
                            )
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
                                R, rinfo = update_fitonly_R(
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
                                match_reference_fitonly(cfg, root, report, goal)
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
            match_reference_fitonly(cfg, root, report, goal)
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
