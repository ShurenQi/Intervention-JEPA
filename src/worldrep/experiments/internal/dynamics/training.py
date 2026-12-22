"""Train action predictors on frozen representations."""

from worldrep.common.io import write_tensor as _write_tensor

from worldrep.common.io import write_json
import copy
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import time
import traceback

import torch
from torch.nn.parallel import DistributedDataParallel
import yaml

from worldrep.data.controlled.dataset import ControlledImageNet
from worldrep.common.paths import local_path
from worldrep.common.paths import metrics_path
from worldrep.data.controlled.loader import close_iterator
from worldrep.experiments.internal.metrics import choose_indices
from worldrep.experiments.internal.metrics import paired_interval
import worldrep.experiments.internal.representation.distributed as ddp
from worldrep.data.controlled.actions import contact_sheet
from worldrep.data.controlled.actions import build_action_sample
from worldrep.data.controlled.actions import square_sample
from worldrep.data.controlled.actions import data_digest
from worldrep.models.dynamics import ActionPredictor

from contextlib import nullcontext

from torch import nn
from torch.utils.data import Dataset, DataLoader

from worldrep.data.controlled.loader import loader_options
from worldrep.data.controlled.actions import collate

from worldrep.experiments.internal.dynamics.evaluation import evaluate_actions
from worldrep.experiments.internal.dynamics.readouts import prepare_heads
from worldrep.experiments.internal.dynamics.readouts import render_probe_review
from worldrep.models.vision import load_pretrained
from worldrep.common.io import utc
from worldrep.common.provenance import source_hashes
from worldrep.experiments.internal.representation.identity import model_digest
from worldrep.common.io import file_lock
from worldrep.experiments.internal.representation.identity import tensor_digest


class ActionDataset(Dataset):
    def __init__(self, worlds, indices, epoch):
        if worlds.split != "train":
            raise ValueError("Action-predictor training requires TRAIN originals")
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Action epoch must be a nonnegative integer")
        self.worlds, self.indices, self.epoch = worlds, tuple(indices), epoch
        if (
            not self.indices
            or len(set(self.indices)) != len(self.indices)
            or any(
                not isinstance(i, int) or i < 0 or i >= len(worlds)
                for i in self.indices
            )
        ):
            raise ValueError("Action training indices must be distinct valid originals")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return build_action_sample(self.worlds, self.indices[index], self.epoch)


def training_loader(
    worlds, indices, cfg, device, epoch, start_batch=0, *, max_batches=None
):
    """Partition one global permutation equally across training ranks."""
    data = ActionDataset(worlds, indices, epoch)
    count = cfg["train"]["batch_size"]
    ranks, rank = ddp.size(), ddp.rank()
    if (
        not isinstance(count, int)
        or count < 1
        or count % ranks
        or len(data) % count
        or not 0 <= rank < ranks
    ):
        raise ValueError(
            "Action original count/global batch must divide exactly into equal ranks"
        )
    batches = len(data) // count
    if not isinstance(start_batch, int) or not 0 <= start_batch <= batches:
        raise ValueError("Invalid action start_batch")
    if max_batches is not None and (
        not isinstance(max_batches, int) or max_batches < 0
    ):
        raise ValueError("Invalid action max_batches")
    permutation = torch.randperm(
        len(data), generator=torch.Generator().manual_seed(cfg["seed"] + epoch + 3107)
    ).tolist()
    local_count = count // ranks
    end = batches if max_batches is None else min(batches, start_batch + max_batches)
    own = [
        permutation[
            i * count + rank * local_count : i * count + (rank + 1) * local_count
        ]
        for i in range(start_batch, end)
    ]
    options_cfg = dict(cfg, train=dict(cfg["train"], worker_threads=1))
    options = loader_options(options_cfg, device)
    options["collate_fn"] = collate
    return DataLoader(data, batch_sampler=own, **options)


def _optimizer_contract(encoder, predictor, optimizer):
    if encoder.training or any(
        p.requires_grad or p.grad is not None for p in encoder.parameters()
    ):
        raise ValueError(
            "Frozen encoder must be eval, requires_grad=False, and have no gradients"
        )
    if ddp.active() and not isinstance(predictor, DistributedDataParallel):
        raise ValueError("Distributed action training requires a DDP predictor")
    expected = {id(p) for p in predictor.parameters() if p.requires_grad}
    actual = [id(p) for group in optimizer.param_groups for p in group["params"]]
    if not expected or set(actual) != expected or len(actual) != len(expected):
        raise ValueError(
            "Optimizer must contain exactly the trainable Phi parameters, never E/R/q"
        )


def one_step(encoder, predictor, batch, optimizer, normalizer, cfg, device):
    """Update Phi using masked feature error normalized by training variance.

    Each original and each valid patch receive equal weight."""
    _optimizer_contract(encoder, predictor, optimizer)
    normalizer = float(normalizer)
    if not math.isfinite(normalizer) or normalizer <= 0:
        raise ValueError("Fixed TRAIN normalizer must be finite and positive")
    ids = batch.get("ids", ())
    n = len(ids)
    if n < 1 or len(set(ids)) != n:
        raise ValueError("Action update requires distinct nonempty original IDs")
    for key in ("source", "acted", "action", "action_valid"):
        if key not in batch or len(batch[key]) != n:
            raise ValueError("Missing or mismatched action training tensor " + key)
    micro = cfg["train"]["micro_batch_size"]
    clip = cfg["train"].get("gradient_clip", 1.0)
    if not isinstance(micro, int) or micro < 1 or not math.isfinite(clip) or clip <= 0:
        raise ValueError("Require positive micro batch and gradient clip")
    counts = ddp.objects(n)
    if len(set(counts)) != 1:
        raise ValueError("Action DDP rank batches must have equal original counts")
    predictor.train()
    optimizer.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    raw = torch.zeros((), device=device, dtype=torch.float64)
    selections = [slice(i, min(i + micro, n)) for i in range(0, n, micro)]
    for index, part in enumerate(selections):
        with torch.no_grad(), torch.autocast(device_type=device.type, enabled=False):
            source = encoder(
                batch["source"][part].to(device, non_blocking=True).float()
            ).float()
            target = encoder(
                batch["acted"][part].to(device, non_blocking=True).float()
            ).float()
        if (
            source.shape != target.shape
            or source.ndim != 3
            or not torch.isfinite(source).all()
            or not torch.isfinite(target).all()
        ):
            raise ValueError("Frozen action carriers must be finite matching [B,M,D]")
        action = batch["action"][part].to(device, non_blocking=True).float()
        valid = batch["action_valid"][part].to(device, non_blocking=True)
        if (
            valid.shape != source.shape[:2]
            or torch.any((valid != 0) & (valid != 1))
            or torch.any(valid.sum(1) == 0)
        ):
            raise ValueError("Correct-action training mask must be binary and nonempty")
        last = index == len(selections) - 1
        context = (
            predictor.no_sync()
            if isinstance(predictor, DistributedDataParallel) and not last
            else nullcontext()
        )
        with context:
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=bool(cfg["train"].get("bf16", True) and device.type == "cuda"),
            ):
                predicted = predictor(source, action)
            if predicted.shape != target.shape:
                raise ValueError("Phi must predict the same spatial carrier interface")
            error = (predicted.float() - target).square().sum(-1)
            per_original = (error * valid).sum(1) / valid.sum(1)
            fraction = len(source) / n
            loss = per_original.mean() / normalizer * fraction
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite action loss; no optimizer update")
            loss.backward()
            raw += per_original.detach().double().sum() / n
    grad_norm = nn.utils.clip_grad_norm_(
        predictor.parameters(), clip, error_if_nonfinite=True
    )
    optimizer.step()
    if ddp.active():
        torch.distributed.all_reduce(raw)
        raw /= ddp.size()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return dict(
        loss=float(raw) / normalizer,
        raw_feature_SSE=float(raw),
        grad_norm=float(grad_norm),
        seconds=time.perf_counter() - started,
        originals=sum(counts),
        originals_per_rank=counts,
        optimizer_updates=1,
        normalization="fixed TRAIN source spatial variance",
        visibility="correct action_valid only; candidate controls do not affect training",
    )


BASES = {
    "joint": ("representation", "joint"),
    "zero": ("representation", "zero"),
    "anchor": ("representation", "anchor"),
}


def resolve_path(value):
    return local_path(value)


def write_tensor(path, value):
    if ddp.leader():
        _write_tensor(path, value)


def read_config(path):
    path = Path(path)
    text = path.read_text("utf-8")
    return resolve_config(
        json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    )


def resolve_config(raw):
    cfg = copy.deepcopy(raw)
    if not isinstance(cfg, dict) or not isinstance(
        cfg.get("inputs", {}).get("representation_output"), str
    ):
        raise ValueError(
            "Declare the completed representation output for action training"
        )
    if (
        not isinstance(cfg, dict)
        or not cfg.get("bases")
        or len(set(cfg["bases"])) != len(cfg["bases"])
    ):
        raise ValueError("Configure distinct frozen bases")
    if any(base not in BASES for base in cfg["bases"]):
        raise ValueError("Unknown frozen base")
    t, data = cfg["train"], cfg["data"]
    integers = [
        cfg["seed"],
        data["train_originals"],
        data["dev_originals"],
        data["probe_originals"],
        data["box_probe_originals"],
        t["batch_size"],
        t["micro_batch_size"],
        t["epochs"],
        t["checkpoint_every_steps"],
        t["workers"],
    ]
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in integers):
        raise ValueError("Invalid integer action-study setting")
    if min(integers[1:-1]) < 1 or t["batch_size"] < 2 or data["dev_originals"] < 2:
        raise ValueError(
            "Action study needs nonempty batches and independent held-out originals"
        )
    if (
        data["train_originals"] % t["batch_size"]
        or data["box_probe_originals"] < data["probe_originals"]
    ):
        raise ValueError(
            "Use complete global batches and a nested expanded TRAIN probe"
        )
    if (
        any(not math.isfinite(t[k]) or t[k] <= 0 for k in ("lr", "gradient_clip"))
        or not 0 < t["warmup_fraction"] < 1
    ):
        raise ValueError("Invalid Phi learning-rate schedule")
    if not math.isfinite(t["weight_decay"]) or t["weight_decay"] < 0:
        raise ValueError("Invalid Phi weight decay")
    nodes = cfg["evaluation"]["epochs"]
    if (
        not isinstance(nodes, list)
        or 0 not in nodes
        or t["epochs"] not in nodes
        or any(not isinstance(e, int) or not 0 <= e <= t["epochs"] for e in nodes)
    ):
        raise ValueError("Include zero/final evaluation and valid epoch nodes")
    per_epoch = data["train_originals"] // t["batch_size"]
    cfg["budget"] = dict(
        TRAIN_subset_originals=data["train_originals"],
        updates_per_epoch=per_epoch,
        total_updates=per_epoch * t["epochs"],
        qualification_epochs=t["epochs"],
        subset_epochs_not_full_ImageNet100_epochs=True,
        train_interventions=False,
        square_loss=False,
        encoder_relation_readout_updates=0,
    )
    return cfg


def learning_rate(cfg, update):
    """Evaluate the learning rate at the one-based optimizer step."""
    total = cfg["budget"]["total_updates"]
    warm = max(1, math.ceil(total * cfg["train"]["warmup_fraction"]))
    if not 1 <= update <= total:
        raise ValueError("Phi update outside the complete schedule")
    if update <= warm:
        multiplier = update / warm
    else:
        progress = (update - warm) / max(1, total - warm)
        multiplier = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
    return cfg["train"]["lr"] * multiplier


def scientific_identity(cfg):
    return dict(
        seed=cfg["seed"],
        protocol=cfg["protocol"],
        carrier=cfg["relation"]["carrier_layer"],
        pretrained=cfg["pretrained"],
        data={
            key: cfg["data"][key]
            for key in (
                "index",
                "classes",
                "dev_fraction",
                "view_extent",
                "shared_blur_probability",
            )
        },
    )


def load_inputs(cfg):
    from worldrep.experiments.internal.representation.checkpoints import (
        load_stopped_run,
    )

    directory = resolve_path(cfg["inputs"]["representation_output"])
    with file_lock(directory / ".run.lock"):
        states, metadata = load_stopped_run(directory, lock_held=True)
    records = {}
    for base in cfg["bases"]:
        arm = base
        found = [record for record in states if record["arm"] == arm]
        if len(found) != 1:
            raise ValueError("Missing frozen representation arm " + arm)
        record = found[0]
        state, provenance = record["state"], record["provenance"]
        if (
            state["step"] != state["config"]["train"]["steps"]
            or state["config"]["train"].get("epochs") != 100
            or provenance.get("reported_status", "completed") != "completed"
        ):
            raise ValueError(
                "Complete the 100-epoch representation arm before action training"
            )
        records[base] = record
    identities = [scientific_identity(r["state"]["config"]) for r in records.values()]
    if any(i != identities[0] for i in identities[1:]) or identities[0]["carrier"] != 6:
        raise ValueError(
            "Frozen bases differ in data/action/carrier scientific contract"
        )
    if identities[0]["protocol"].get("family") != "rotation-mirror-v1":
        raise ValueError("Current action study uses the rotation-mirror protocol")
    if len({r["state"]["pretrained_sha256"] for r in records.values()}) != 1:
        raise ValueError("Frozen bases have different pretrained starting identities")
    return records, {"representation": metadata}


def data_config(record, cfg):
    value = copy.deepcopy(record["state"]["config"])
    value["train"].update(micro_batch_size=cfg["train"]["micro_batch_size"], workers=0)
    return value


def load_frozen(record, scientific, device):
    model, manifest = load_pretrained(scientific, device)
    saved = record["state"]
    if manifest["sha256"] != saved["pretrained_sha256"]:
        raise ValueError("Pretrained identity differs from frozen model provenance")
    model.load_state_dict(saved["model"], strict=True)
    model.eval().requires_grad_(False)
    R = saved["relations"].detach().float().cpu().clone()
    q = torch.cat(
        (saved["head"]["readout.weight"].T, saved["head"]["readout.bias"][None]), 0
    )
    if R.shape != (4, model.channels, model.channels) or q.shape != (
        model.channels + 1,
        4,
    ):
        raise ValueError("Frozen relation/readout dimensions do not match the carrier")
    for tensor in list(model.state_dict().values()) + [R, q]:
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise FloatingPointError("Nonfinite frozen input")
    if float((R @ R.transpose(1, 2) - torch.eye(model.channels)).abs().max()) > 0.005:
        raise ValueError("Input R is not orthogonal")
    return model, R


def frozen_digest(model, R, heads):
    return dict(
        encoder=model_digest(model),
        R=tensor_digest([("R", R)]),
        readouts={name: tensor_digest([("q", q)]) for name, q in heads.items()},
    )


def validate_data(worlds, root):
    """Validate indexed originals and action samples."""
    selected = choose_indices(worlds, 3, worlds.cfg["seed"] + 1709)
    drawing = contact_sheet(worlds, selected, root / "data.png")
    rows = []
    for i in selected:
        rows.extend([data_digest(build_action_sample(worlds, i))["sha256"]])
        for g in worlds.protocol.primitives:
            rows.append(data_digest(square_sample(worlds, i, g))["sha256"])
    drawing.update(
        real_data_sha256=rows,
        image_sha256=hashlib.sha256((root / "data.png").read_bytes()).hexdigest(),
    )
    return drawing


def qualification(node):
    a = node["actions"]
    feature = a["feature_comparisons"]
    head = a["readouts"]["balanced_TRAIN_q"]["comparisons"]
    positive = lambda row: row is not None and row["lower"] > 0
    squares = {}
    for name, value in node["squares"].items():
        physical = value["readouts"]["balanced_TRAIN_q"]["paths"]
        squares[name] = dict(
            lhs_RGB=physical["lhs"]["RGB_MSE"],
            rhs_RGB=physical["rhs"]["RGB_MSE"],
            oracle_RGB=physical["oracle"]["RGB_MSE"],
            lhs_feature_normalized=value["feature_paths"]["lhs"][
                "normalized_feature_SSE"
            ],
            rhs_feature_normalized=value["feature_paths"]["rhs"][
                "normalized_feature_SSE"
            ],
            path_discrepancy_normalized=value["path_discrepancies"]["R"][
                "normalized_feature_SSE"
            ],
        )
    return dict(
        correct_vs_shuffled_feature_CI_positive=positive(
            feature["wrong_action_minus_Phi"]
        ),
        learned_residual_vs_coordinate_feature_CI_positive=positive(
            feature["coordinate_minus_Phi"]
        ),
        RGB_vs_coordinate_CI_positive=positive(
            head["coordinate_minus_Phi"]["RGB_CI95"]
        ),
        feature_normalized=a["feature_paths"]["Phi"]["normalized_feature_SSE"],
        coordinate_feature_normalized=a["feature_paths"]["coordinate"][
            "normalized_feature_SSE"
        ],
        RGB=a["readouts"]["balanced_TRAIN_q"]["paths"]["Phi"]["RGB_MSE"],
        oracle_RGB=a["readouts"]["balanced_TRAIN_q"]["paths"]["oracle"]["RGB_MSE"],
        squares=squares,
        interpretation="Correct-condition advantage at zero residual can be analytic; learned increment requires the coordinate comparison. Small square discrepancy alone is insufficient.",
    )


def paired_bases(root, report):
    """Compare bases at matched training budgets and held-out queries."""
    bases = list(report["models"])
    if len(bases) != 2:
        return {}
    left, right = bases
    A, B = report["models"][left], report["models"][right]
    common = sorted(set(A["nodes"]) & set(B["nodes"]), key=int)
    result = {}
    for epoch in common:
        x = json.loads((root / A["nodes"][epoch]["file"]).read_text("utf-8"))[
            "evaluation"
        ]
        y = json.loads((root / B["nodes"][epoch]["file"]).read_text("utf-8"))[
            "evaluation"
        ]
        if (
            x["query_sha256"] != y["query_sha256"]
            or A["nodes"][epoch]["training_sequence_sha256"]
            != B["nodes"][epoch]["training_sequence_sha256"]
        ):
            raise ValueError(
                "Frozen bases received different action originals/worlds/conditions"
            )
        row = dict(epoch=int(epoch), left=left, right=right, actions={}, squares={})
        for section, queries in (
            ("actions", {"single": (x["actions"], y["actions"])}),
            ("squares", {g: (x["squares"][g], y["squares"][g]) for g in x["squares"]}),
        ):
            for name, (a, b) in queries.items():
                values = {}
                for q in a["readouts"]:
                    values[q] = {}
                    for path, p in a["readouts"][q]["paths"].items():
                        other = b["readouts"][q]["paths"][path]
                        if p["ids"] != other["ids"] or p["box_ids"] != other["box_ids"]:
                            raise ValueError("Unpaired action outcome identities")
                        values[q][path] = {
                            metric: (
                                paired_interval(
                                    torch.tensor(p[key]) - torch.tensor(other[key]),
                                    1000,
                                    0.95,
                                    9131,
                                )
                                if p[key] is not None and len(p[key]) >= 2
                                else None
                            )
                            for metric, key in (
                                ("RGB_left_minus_right_CI95", "per_original_RGB_MSE"),
                                ("box_left_minus_right_CI95", "per_original_box_MSE"),
                            )
                        }
                row[section][name] = values
        result[epoch] = row
    return result


def save_checkpoint(path, predictor, optimizer, record, setup, run_sha, base, device):
    rng = ddp.gather_rng(device)
    write_tensor(
        path,
        dict(
            format="world-frozen-action-checkpoint-v1",
            run_sha256=run_sha,
            base=base,
            predictor=predictor.state_dict(),
            optimizer=optimizer.state_dict(),
            step=record["step"],
            committed_record=copy.deepcopy(record),
            world_size=ddp.size(),
            rng_by_rank=rng,
            setup_sha256=setup["setup_sha256"],
        ),
    )


def _reconcile(path, step):
    if path.exists():
        lines = path.read_text("utf-8").splitlines()
        rows = []
        for index, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                if index != len(lines) - 1:
                    raise ValueError(
                        "Corrupt action metrics before the final interrupted line"
                    )
        rows = [r for r in rows if r["step"] <= step]
        path.write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows), "utf-8"
        )


def run(
    cfg,
    device,
    *,
    resume=False,
    max_steps=0,
    audit_only=False,
):
    root = resolve_path(cfg["output"])

    bundle = resolve_path(cfg["inputs"]["representation_output"])
    if bundle == root or bundle.is_relative_to(root):
        raise ValueError("Action output contains its representation input")
    root.mkdir(parents=True, exist_ok=True)
    report = dict(
        status="running",
        phase="verifying_inputs",
        pid=os.getpid(),
        started_utc=utc(),
        updated_utc=utc(),
        config=cfg,
        models={},
        scope="Action-predictor training on frozen E, R and q.",
    )
    owned = False
    compatible_report = False
    with ExitStack() as locks:
        try:
            lock_error = None
            if ddp.leader():
                try:
                    locks.enter_context(file_lock(root / ".run.lock"))
                    owned = True
                except Exception:
                    lock_error = traceback.format_exc()
            lock_error = ddp.broadcast(lock_error)
            if lock_error:
                raise ValueError(lock_error)
            records, inputs = ddp.leader_call(load_inputs, cfg)

            scientific = data_config(next(iter(records.values())), cfg)
            train, dev = ControlledImageNet(scientific, "train"), ControlledImageNet(
                scientific, "dev"
            )
            if max(
                cfg["data"]["train_originals"], cfg["data"]["box_probe_originals"]
            ) > len(train) or cfg["data"]["dev_originals"] > len(dev):
                raise ValueError("Insufficient originals for action qualification")
            ti = choose_indices(
                train, cfg["data"]["train_originals"], cfg["seed"] + 3101
            )
            di = choose_indices(dev, cfg["data"]["dev_originals"], cfg["seed"] + 1709)
            hashes = source_hashes()
            data_identity = dict(
                train_fingerprint=train.fingerprint,
                dev_fingerprint=dev.fingerprint,
                selected_TRAIN_ids_sha256=hashlib.sha256(
                    "\n".join(train.records[i]["id"] for i in ti).encode()
                ).hexdigest(),
                selected_DEV_ids_sha256=hashlib.sha256(
                    "\n".join(dev.records[i]["id"] for i in di).encode()
                ).hexdigest(),
            )
            run_sha = hashlib.sha256(
                json.dumps(
                    dict(config=cfg, inputs=inputs, sources=hashes, data=data_identity),
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            existing = ddp.leader_call(
                lambda: (
                    json.loads((root / "checks.json").read_text("utf-8"))
                    if (root / "checks.json").exists()
                    else None
                )
            )
            if existing:
                if existing.get("run_sha256") != run_sha:
                    raise ValueError(
                        "Action inputs, configuration or source changed; use a new output"
                    )
                if not resume and any(
                    (root / b / "checkpoint.pt").exists() for b in cfg["bases"]
                ):
                    raise ValueError("Action predictor checkpoint exists; resume it")
                report = existing
            compatible_report = True
            report.update(
                status="running",
                phase="data_visual_audit",
                pid=os.getpid(),
                updated_utc=utc(),
                config=cfg,
                run_sha256=run_sha,
                diagnostic_source_hashes=hashes,
                inputs=inputs,
                data_identity=data_identity,
                distributed=dict(
                    world_size=ddp.size(),
                    implementation="DDP Phi; both ranks compute the same frozen-base experiment",
                ),
            )
            if ddp.leader():
                write_json(root / "checks.json", report)
            report["data_review"] = ddp.leader_call(validate_data, dev, root)
            if audit_only:
                report.update(status="audited", phase="data_ready", updated_utc=utc())
                if ddp.leader():
                    write_json(root / "checks.json", report)
                return report
            per_epoch, total = (
                cfg["budget"]["updates_per_epoch"],
                cfg["budget"]["total_updates"],
            )
            done_this_call = 0
            for base in cfg["bases"]:
                record = records[base]
                progress = report["models"].setdefault(
                    base,
                    dict(
                        status="pending",
                        step=0,
                        epoch=0,
                        nodes={},
                        training_sequence_sha256=hashlib.sha256(
                            b"action-sequence-v1"
                        ).hexdigest(),
                        provenance={
                            k: v
                            for k, v in record["provenance"].items()
                            if k != "current_state_evaluation"
                        },
                        frozen_base_epoch=record["state"]["step"]
                        / record["state"]["config"]["budget"][
                            "backbone_updates_per_epoch"
                        ],
                    ),
                )
                report.update(
                    active_base=base, phase="frozen_base_setup", updated_utc=utc()
                )
                if ddp.leader():
                    write_json(root / "checks.json", report)
                model, R = load_frozen(record, data_config(record, cfg), device)
                if len(set(ddp.objects(model_digest(model)))) != 1:
                    raise ValueError("Ranks loaded different frozen encoders")
                directory = root / base
                directory.mkdir(parents=True, exist_ok=True)
                setup_path = directory / "setup.pt"
                has_setup = ddp.broadcast(setup_path.exists() if ddp.leader() else None)
                if has_setup:
                    setup = torch.load(
                        setup_path, map_location="cpu", weights_only=True
                    )
                    if setup["run_sha256"] != run_sha or setup["base"] != base:
                        raise ValueError("Frozen Phi setup contract changed")
                else:
                    heads, head_meta, normalizer = ddp.leader_call(
                        prepare_heads,
                        model,
                        record["state"]["head"],
                        train,
                        scientific,
                        device,
                        probe_originals=cfg["data"]["probe_originals"],
                        box_probe_originals=cfg["data"]["box_probe_originals"],
                        micro_batch=cfg["train"]["micro_batch_size"],
                    )
                    setup = dict(
                        format="world-frozen-action-setup-v1",
                        base=base,
                        run_sha256=run_sha,
                        heads=heads,
                        head_metadata=head_meta,
                        normalizer=normalizer,
                        frozen_digest=frozen_digest(model, R, heads),
                    )
                    write_tensor(setup_path, setup)
                    ddp.leader_call(
                        render_probe_review,
                        model,
                        heads,
                        dev,
                        di[:3],
                        directory / "probe-review.png",
                        device,
                    )
                setup["setup_sha256"] = ddp.leader_call(
                    lambda: hashlib.sha256(setup_path.read_bytes()).hexdigest()
                )
                heads, normalizer = setup["heads"], setup["normalizer"]
                if frozen_digest(model, R, heads) != setup["frozen_digest"]:
                    raise ValueError("Frozen E/R/readout setup no longer matches")
                torch.manual_seed(cfg["seed"] + 3901)
                predictor = ActionPredictor(model.channels, model.patch_hw).to(device)
                optimizer = torch.optim.AdamW(
                    predictor.parameters(),
                    lr=cfg["train"]["lr"],
                    weight_decay=cfg["train"]["weight_decay"],
                )
                checkpoint = directory / "checkpoint.pt"
                if ddp.broadcast(checkpoint.exists() if ddp.leader() else None):
                    saved = torch.load(
                        checkpoint, map_location="cpu", weights_only=True
                    )
                    if (
                        not resume
                        or saved["run_sha256"] != run_sha
                        or saved["base"] != base
                        or saved.get("format") != "world-frozen-action-checkpoint-v1"
                        or saved["setup_sha256"] != setup["setup_sha256"]
                        or saved["world_size"] != ddp.size()
                        or saved["committed_record"]["step"] != saved["step"]
                    ):
                        raise ValueError(
                            "Phi checkpoint/config/source/commit/world-size mismatch"
                        )
                    predictor.load_state_dict(saved["predictor"], strict=True)
                    optimizer.load_state_dict(saved["optimizer"])
                    progress = copy.deepcopy(saved["committed_record"])
                    report["models"][base] = progress
                    ddp.restore_rank_rng(saved["rng_by_rank"], device)
                current = progress["step"]
                if not 0 <= current <= total:
                    raise ValueError("Invalid committed Phi step")
                if (
                    current == total
                    and str(cfg["train"]["epochs"]) in progress["nodes"]
                ):
                    if frozen_digest(model, R, heads) != setup["frozen_digest"] or any(
                        p.grad is not None for p in model.parameters()
                    ):
                        raise ValueError(
                            "Frozen E/R/q violated the completed checkpoint contract"
                        )
                    progress.update(
                        status="completed", phase="done", frozen_bitwise_unchanged=True
                    )
                    if ddp.leader():
                        write_json(
                            root / (base + ".json"),
                            dict(
                                progress,
                                run_sha256=run_sha,
                                pid=os.getpid(),
                                updated_utc=utc(),
                            ),
                        )
                    model = R = predictor = optimizer = None
                    continue
                wrapper = (
                    DistributedDataParallel(
                        predictor,
                        device_ids=[device.index] if device.type == "cuda" else None,
                        broadcast_buffers=False,
                    )
                    if ddp.active()
                    else predictor
                )
                log = metrics_path(directory)
                if ddp.leader():
                    log.parent.mkdir(parents=True, exist_ok=True)
                    _reconcile(log, current)
                progress.update(status="running", phase="training")

                def publish():
                    report.update(
                        step=progress["step"],
                        epoch=progress["epoch"],
                        updated_utc=utc(),
                        last=progress.get("last", {}),
                    )
                    if ddp.leader():
                        write_json(
                            root / (base + ".json"),
                            dict(
                                progress,
                                run_sha256=run_sha,
                                pid=os.getpid(),
                                updated_utc=utc(),
                            ),
                        )
                        write_json(root / "checks.json", report)

                def evaluate(epoch):
                    report["phase"] = "evaluation"
                    progress["phase"] = "evaluation"
                    publish()
                    node = ddp.leader_call(
                        evaluate_actions,
                        model,
                        predictor,
                        R,
                        heads,
                        dev,
                        di,
                        device,
                        micro_batch=cfg["train"]["micro_batch_size"],
                    )
                    if frozen_digest(model, R, heads) != setup["frozen_digest"]:
                        raise ValueError(
                            "Frozen base or readout changed during Phi training"
                        )
                    file = Path(base) / "evaluations" / ("epoch-%03d.json" % epoch)
                    summary = qualification(node)
                    if ddp.leader():
                        write_json(
                            root / file,
                            dict(
                                base=base,
                                epoch=epoch,
                                step=progress["step"],
                                run_sha256=run_sha,
                                training_sequence_sha256=progress[
                                    "training_sequence_sha256"
                                ],
                                evaluation=node,
                                qualification=summary,
                                readout_metadata=setup["head_metadata"],
                            ),
                        )
                    progress["nodes"][str(epoch)] = dict(
                        file=file.as_posix(),
                        qualification=summary,
                        training_sequence_sha256=progress["training_sequence_sha256"],
                        query_sha256=node["query_sha256"],
                        seconds=node["seconds"],
                    )
                    progress["phase"] = "training"
                    report["phase"] = "training"
                    publish()

                if current == 0 and "0" not in progress["nodes"]:
                    evaluate(0)
                    save_checkpoint(
                        checkpoint,
                        predictor,
                        optimizer,
                        progress,
                        setup,
                        run_sha,
                        base,
                        device,
                    )
                while current < total:
                    epoch, offset = divmod(current, per_epoch)
                    remaining = per_epoch - offset
                    if max_steps:
                        remaining = min(remaining, max_steps - done_this_call)
                    if remaining <= 0:
                        break
                    iterator = iter(
                        training_loader(
                            train, ti, cfg, device, epoch, offset, max_batches=remaining
                        )
                    )
                    try:
                        for _ in range(remaining):
                            waited = time.perf_counter()
                            batch = next(iterator)
                            wait = time.perf_counter() - waited
                            digests = ddp.objects(data_digest(batch)["original_sha256"])
                            ordered = [row for shard in digests for row in shard]
                            digest = hashlib.sha256(
                                json.dumps(ordered, sort_keys=True).encode()
                            ).hexdigest()
                            progress["training_sequence_sha256"] = hashlib.sha256(
                                (progress["training_sequence_sha256"] + digest).encode()
                            ).hexdigest()
                            lr = learning_rate(cfg, current + 1)
                            for group in optimizer.param_groups:
                                group["lr"] = lr
                            row = one_step(
                                model,
                                wrapper,
                                batch,
                                optimizer,
                                normalizer,
                                cfg,
                                device,
                            )
                            current += 1
                            done_this_call += 1
                            row.update(
                                step=current,
                                epoch=current / per_epoch,
                                base=base,
                                lr=lr,
                                data_wait_seconds=wait,
                                original_and_action_sha256=digest,
                                phase="Phi",
                            )
                            progress.update(
                                step=current, epoch=current / per_epoch, last=row
                            )
                            if ddp.leader():
                                with log.open("a", encoding="utf-8") as stream:
                                    stream.write(
                                        json.dumps(row, allow_nan=False) + "\n"
                                    )
                                if current % 10 == 0:
                                    print(
                                        base,
                                        "Phi",
                                        current,
                                        "/",
                                        total,
                                        "loss",
                                        row["loss"],
                                        flush=True,
                                    )
                            publish()
                            if current % cfg["train"]["checkpoint_every_steps"] == 0:
                                save_checkpoint(
                                    checkpoint,
                                    predictor,
                                    optimizer,
                                    progress,
                                    setup,
                                    run_sha,
                                    base,
                                    device,
                                )
                        if next(iterator, None) is not None:
                            raise ValueError(
                                "Action loader exceeded the bounded training interval"
                            )
                    finally:
                        close_iterator(iterator)
                    if (
                        current % per_epoch == 0
                        and current // per_epoch in cfg["evaluation"]["epochs"]
                    ):
                        evaluate(current // per_epoch)
                    save_checkpoint(
                        checkpoint,
                        predictor,
                        optimizer,
                        progress,
                        setup,
                        run_sha,
                        base,
                        device,
                    )
                    if max_steps and done_this_call >= max_steps:
                        break
                progress.update(
                    status="completed" if current == total else "checkpointed",
                    phase="done" if current == total else "ready",
                )
                if frozen_digest(model, R, heads) != setup["frozen_digest"] or any(
                    p.grad is not None for p in model.parameters()
                ):
                    raise ValueError("Frozen E/R/q violated the training contract")
                progress["frozen_bitwise_unchanged"] = True
                publish()
                save_checkpoint(
                    checkpoint,
                    predictor,
                    optimizer,
                    progress,
                    setup,
                    run_sha,
                    base,
                    device,
                )
                matched = ddp.leader_call(paired_bases, root, report)
                if ddp.leader():
                    write_json(
                        root / "comparisons.json",
                        dict(
                            run_sha256=run_sha,
                            matched_epochs=matched,
                            scope="Matched Phi budgets, different frozen-base pretraining histories; no causal recipe attribution",
                        ),
                    )
                model = R = predictor = wrapper = optimizer = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if max_steps and done_this_call >= max_steps:
                    break
            complete = all(
                report["models"].get(b, {}).get("step") == total for b in cfg["bases"]
            )
            report.update(
                status="completed" if complete else "checkpointed",
                phase="done" if complete else "ready",
                updated_utc=utc(),
            )
            if ddp.leader():
                write_json(root / "checks.json", report)
            return report
        except BaseException:
            if (
                ddp.leader()
                and owned
                and (compatible_report or not (root / "checks.json").exists())
            ):
                failure = traceback.format_exc()
                active = report.get("active_base")
                if active in report["models"]:
                    report["models"][active].update(status="failed", error=failure)
                report.update(status="failed", error=failure, updated_utc=utc())
                write_json(root / "checks.json", report)
            raise
