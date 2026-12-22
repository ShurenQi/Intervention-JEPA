"""Shared prepared initialization and matched ablation comparisons."""

import copy
import hashlib
import json
import math
from pathlib import Path

import torch

from worldrep.common.io import sha256
from worldrep.common.paths import local_path
from worldrep.common.paths import metrics_path


def state_digest(state):
    value = hashlib.sha256()
    for name, tensor in state.items():
        value.update(name.encode("utf-8"))
        value.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return value.hexdigest()


def scientific_config(cfg):
    result = copy.deepcopy(cfg)
    for key in ("output", "launcher", "budget", "common_initialization"):
        result.pop(key, None)
    result["train"].pop("variants", None)
    return result


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def history(path, goal):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            break
        if row["step"] > goal:
            break
        rows.append(row)
    if [row["step"] for row in rows] != list(range(1, goal + 1)):
        raise ValueError("Reference metrics must cover every committed joint update")
    if any(row.get("phase") != "J" for row in rows):
        raise ValueError("Reference must use joint updates")
    return rows


def verify_sequences(reference, candidate):
    if len(reference) != len(candidate):
        raise ValueError(
            "Reference and candidate have different original/update budgets"
        )
    audited = 0
    for left, right in zip(reference, candidate):
        if left["step"] != right["step"] or not left.get("original_batch_sha256"):
            raise ValueError("Missing ordered original audit")
        for key in ("original_batch_sha256", "controlled_world_and_views_sha256"):
            if left.get(key) != right.get(key):
                raise ValueError(
                    "Compared arms received different originals/worlds/views"
                )
        audited += left.get("controlled_world_and_views_sha256") is not None
    if not audited:
        raise ValueError("Missing world/zero-view audit")
    return audited


def import_prepared_setup(cfg, world_size, *, recipe):
    """Initialize an ablation from the shared four-rank state."""
    from worldrep.experiments.internal.representation.distributed import write_json
    from worldrep.experiments.internal.representation.distributed import write_tensor
    from worldrep.common.provenance import source_hashes
    from worldrep.common.io import utc

    root = local_path(cfg["output"])
    parent = local_path(cfg["common_initialization"])
    arms = cfg["train"]["variants"]
    if (
        root == parent
        or cfg["train"]["mode"] != "joint"
        or len(arms) != 1
        or arms[0] not in ("anchor", "fitonly")
    ):
        raise ValueError("Use a distinct single-arm anchor or fit-only output")
    if world_size != 4:
        raise ValueError(
            "Common-initialization ablations require four preparation and training ranks"
        )
    if (root / "setup.pt").exists() or any(root.glob("*/checkpoint.pt")):
        raise ValueError("Do not overwrite an initialized experiment")
    report = read_json(parent / "checks.json")
    setup = torch.load(parent / "setup.pt", map_location="cpu", weights_only=True)
    sources = source_hashes()
    if (
        report.get("status") not in ("prepared", "running", "checkpointed", "completed")
        or setup.get("config") != report.get("config")
        or scientific_config(cfg) != scientific_config(setup["config"])
    ):
        raise ValueError(
            "Prepare the common joint/zero initialization with the same scientific configuration"
        )
    if (
        setup.get("source_hashes") != sources
        or report.get("source_hashes") != sources
        or set(setup["config"]["train"]["variants"]) != {"joint", "zero"}
    ):
        raise ValueError(
            "Common preparation must use the installed source and joint/zero recipe"
        )
    required = {
        "model",
        "head",
        "relations",
        "head_optimizer",
        "rng",
        "weights",
        "pretrained_sha256",
    }
    if (
        not required.issubset(setup)
        or not setup.get("staged_ready")
        or setup.get("preparation_world_size") != world_size
        or len(setup.get("rng_by_rank", [])) != world_size
        or "adapted" not in report.get("nodes", {})
    ):
        raise ValueError(
            "Complete the four-rank common preparation, including per-rank RNG and initial evaluation"
        )
    if any(
        not math.isfinite(setup["weights"][key]) or setup["weights"][key] <= 0
        for key in ("fit1", "nd1")
    ):
        raise ValueError(
            "Common preparation must retain both calibrated first-order weights"
        )
    files = {
        name: parent / name for name in ("setup.pt", "diagnostic.json", "data.png")
    }
    physics = report["data_physics"]
    if sha256(files["data.png"]) != physics["image_sha256"]:
        raise ValueError("Common preparation image and data audit differ")
    provenance = dict(
        format="common-prepared-initialization-v1",
        parent_output=str(parent),
        files={
            name: dict(path=str(path), sha256=sha256(path))
            for name, path in files.items()
        },
        parent_source_hashes=sources,
        parent_scientific_config=scientific_config(setup["config"]),
        data=report["data"],
        common_weights=setup["weights"],
        inherited_model_sha256=state_digest(setup["model"]),
        inherited_head_sha256=state_digest(setup["head"]),
        inherited=[
            "model",
            "head",
            "relations",
            "head_optimizer",
            "rng",
            "rng_by_rank",
            "weights",
        ],
    )
    imported = dict(setup, config=cfg, source_hashes=sources, common_start=provenance)
    initial = copy.deepcopy(report["nodes"]["adapted"])
    arm_report = {
        key: copy.deepcopy(report[key])
        for key in (
            "data",
            "data_physics",
            "real_semantic_check",
            "gradient_calibration",
            "adaptation",
            "protocol_slots",
        )
    }
    arm_report.update(
        status="prepared",
        phase="ready",
        config=cfg,
        source_hashes=sources,
        started_utc=utc(),
        updated_utc=utc(),
        pid=0,
        common_start=provenance,
        nodes=dict(adapted=initial),
        variants={
            arms[0]: dict(
                step=0,
                status="pending",
                nodes={"0": initial},
                first_order_coefficient_mass=0.0,
                q_main_updates=0,
            )
        },
        recipe=recipe,
    )
    if arms[0] == "fitonly":
        arm_report["variants"]["fitonly"]["nodes"] = {}
        arm_report["effective_posttraining_weights"] = dict(
            fit1=setup["weights"]["fit1"], nd1=0.0
        )
    feature_report = read_json(files["diagnostic.json"])
    feature_report.update(config=cfg, source_hashes=sources, common_start=provenance)
    root.mkdir(parents=True, exist_ok=True)
    (root / "data.png").write_bytes(files["data.png"].read_bytes())
    write_json(root / "diagnostic.json", feature_report)
    write_json(root / "checks.json", arm_report)
    write_tensor(root / "setup.pt", imported)
    return arm_report


def import_common_setup(cfg, *, world_size):
    """Initialize the outcome-only ablation from the common state."""
    if cfg["train"]["variants"] != ["anchor"]:
        raise ValueError("Outcome-only initialization requires the anchor arm")
    return import_prepared_setup(
        cfg,
        world_size,
        recipe=dict(
            training_mode="joint",
            arms=["anchor"],
            carrier_layer=6,
            zero="unchanged LeJEPA",
            first="nd1 only; inherited fixed nd1 weight",
            R="nd1 only; previous R; no feature-Procrustes reseeding",
            common_initialization_used_fit1=True,
        ),
    )


def matched_controls(provenance, goal, current):
    """Load completed control measurements at the matched budget."""
    for item in provenance["files"].values():
        if sha256(item["path"]) != item["sha256"]:
            raise ValueError("Common prepared initialization changed")
    parent = Path(provenance["parent_output"])
    report = read_json(parent / "checks.json")
    if (
        report["source_hashes"] != provenance["parent_source_hashes"]
        or scientific_config(report["config"]) != provenance["parent_scientific_config"]
        or report["data"] != provenance["data"]
    ):
        raise ValueError("Common-parent scientific inputs changed")
    controls = report.get("variants", {})
    if any(
        controls.get(arm, {}).get("step", 0) < goal
        or str(goal) not in controls.get(arm, {}).get("nodes", {})
        for arm in ("joint", "zero")
    ):
        return None, {}
    audited = {
        arm: verify_sequences(history(metrics_path(parent / arm), goal), current)
        for arm in ("joint", "zero")
    }
    return report, audited


def match_reference(cfg, root, report, goal):
    """Attach control comparisons at a matched training node."""
    if "common_start" not in report:
        return
    from worldrep.experiments.internal.representation.monitoring import (
        summarize_matched_node,
    )

    provenance = report["common_start"]
    parent, audited = matched_controls(
        provenance, goal, history(metrics_path(root / "anchor"), goal)
    )
    if parent is None:
        return
    view = dict(report, variants=dict(report["variants"]))
    for arm in ("joint", "zero"):
        view["variants"][arm] = dict(
            nodes={str(goal): parent["variants"][arm]["nodes"][str(goal)]}
        )
    comparison_cfg = copy.deepcopy(cfg)
    comparison_cfg["train"]["variants"] = ["joint", "anchor", "zero"]
    result = summarize_matched_node(view, comparison_cfg, goal)
    result["common_parent"] = dict(
        data_sequences_matched=True,
        audited_world_view_batches=audited,
        parent_output=provenance["parent_output"],
        trainable_arms=["anchor"],
    )
    report.setdefault("science_monitor", {})[str(goal)] = result
