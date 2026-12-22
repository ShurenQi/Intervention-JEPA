"""Resolve data traversals and optimizer-update budgets."""

import copy
import json
import math
from pathlib import Path
import yaml
from worldrep.common.paths import local_path


def resolve_config(raw):
    cfg = copy.deepcopy(raw)
    t, evaluation = (cfg["train"], cfg["evaluation"])
    if t.get("mode") != "joint":
        raise ValueError("Training requires mode=joint")
    if "epochs" not in t:
        return cfg
    epochs = t["epochs"]
    if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 1:
        raise ValueError(
            "epochs must be a positive integer number of original traversals"
        )
    index = json.loads(local_path(cfg["data"]["index"]).read_text(encoding="utf-8"))
    originals = sum((r["split"] == "train" for r in index["records"]))
    if not isinstance(t["batch_size"], int) or t["batch_size"] < 2:
        raise ValueError(
            "The global statistical batch must contain at least two originals"
        )
    batches = originals // t["batch_size"]
    if not batches:
        raise ValueError("No complete statistical batch in TRAIN")
    per_epoch = batches
    t["steps"] = epochs * per_epoch
    ramp, warm = (t.get("ramp_fraction", 0.0), t.get("warmup_fraction", 0.05))
    if ramp != 0 or not 0 < warm < 1:
        raise ValueError("Invalid first-order ramp or learning-rate warmup fraction")
    t["ramp_steps"] = 0
    t["warmup_steps"] = max(1, math.ceil(warm * t["steps"]))
    every_epoch = evaluation.get("every_epoch", False)
    if not isinstance(every_epoch, bool):
        raise ValueError("evaluation.every_epoch must be a boolean")
    points = (
        list(range(1, epochs + 1))
        if every_epoch
        else evaluation.get("epochs", [1, 3, epochs])
    )
    if any((not isinstance(n, int) or n < 1 or n > epochs for n in points)):
        raise ValueError("Evaluation epochs must lie in the complete training horizon")
    evaluation["nodes"] = sorted({0, t["steps"], *(n * per_epoch for n in points)})
    cfg["budget"] = dict(
        train_originals=originals,
        original_batches_per_epoch=batches,
        backbone_updates_per_epoch=per_epoch,
        original_traversals=epochs,
        backbone_updates_per_original_batch=1,
    )
    return cfg


def read_config(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    return resolve_config(
        json.loads(text) if path.suffix == ".json" else yaml.safe_load(text)
    )


def updates_until_epoch(cfg, epoch, committed_steps):
    """Count updates to the target epoch within the configured schedule."""
    if (
        not isinstance(epoch, int)
        or isinstance(epoch, bool)
        or (not 1 <= epoch <= cfg["train"].get("epochs", 0))
    ):
        raise ValueError(
            "--until-epoch must lie within the configured complete epoch horizon"
        )
    goal = epoch * cfg["budget"]["backbone_updates_per_epoch"]
    arms = cfg["train"]["variants"]
    if set(committed_steps) != set(arms):
        raise ValueError("Committed steps must describe every configured arm")
    if any(
        (
            not isinstance(s, int) or isinstance(s, bool) or s < 0
            for s in committed_steps.values()
        )
    ):
        raise ValueError("Committed steps must be nonnegative complete update cycles")
    if all((s >= goal for s in committed_steps.values())):
        return 0
    if any((s > goal for s in committed_steps.values())):
        raise ValueError(
            "An arm has passed the requested matched epoch; choose a later common target"
        )
    return sum((goal - committed_steps[a] for a in arms))
