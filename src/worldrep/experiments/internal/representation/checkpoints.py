"""Load committed representation checkpoints for evaluation."""

import json
from pathlib import Path
from worldrep.common.io import sha256
import re
import torch

STATE_KEYS = frozenset(
    (
        "model",
        "head",
        "relations",
        "step",
        "variant",
        "config",
        "source_hashes",
        "pretrained_sha256",
    )
)
_SAFE_NAME = re.compile("[A-Za-z0-9][A-Za-z0-9_.-]*\\Z")
_SHA256 = re.compile("[0-9a-f]{64}\\Z")


def _json(raw, description):
    try:
        value = json.loads(raw)
    except (ValueError, UnicodeError) as error:
        raise ValueError("Invalid " + description) from error
    if not isinstance(value, dict):
        raise ValueError(description + " must be an object")
    return value


def _arms(cfg):
    arms = cfg.get("train", {}).get("variants")
    if (
        not isinstance(arms, list)
        or not arms
        or any(
            (not isinstance(arm, str) or not _SAFE_NAME.fullmatch(arm) for arm in arms)
        )
        or (len(set(arms)) != len(arms))
    ):
        raise ValueError("Invalid configured arm names")
    if cfg["train"].get("mode") != "joint":
        raise ValueError("Unsupported training cycle in frozen evidence")
    return arms


def _step(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("Invalid committed step")
    return value


def _state(saved, cfg, sources, arm):
    if not isinstance(saved, dict) or not STATE_KEYS.issubset(saved):
        raise ValueError("Missing frozen state fields")
    if (
        saved["config"] != cfg
        or saved["source_hashes"] != sources
        or saved["variant"] != arm
    ):
        raise ValueError("Checkpoint config/source/variant does not match its evidence")
    _step(saved["step"])
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Missing training source identity")
    for key in ("model", "head"):
        if (
            not isinstance(saved[key], dict)
            or not saved[key]
            or any(
                (
                    not isinstance(name, str) or not isinstance(tensor, torch.Tensor)
                    for name, tensor in saved[key].items()
                )
            )
        ):
            raise ValueError("Invalid tensor state " + key)
    if not isinstance(saved["relations"], torch.Tensor):
        raise ValueError("Invalid relation tensor")
    if not isinstance(saved["pretrained_sha256"], str) or not _SHA256.fullmatch(
        saved["pretrained_sha256"]
    ):
        raise ValueError("Missing pretrained identity")
    return {key: saved[key] for key in STATE_KEYS}


def _evaluations(record, step):
    nodes = record.get("nodes", {})
    if not isinstance(nodes, dict):
        raise ValueError("Committed nodes must be an object")
    parsed = []
    for name, node in nodes.items():
        if (
            not isinstance(name, str)
            or not name.isdecimal()
            or (not isinstance(node, dict))
        ):
            raise ValueError("Invalid committed evaluation node")
        node_step = int(name)
        if node_step > step:
            raise ValueError("Evaluation exceeds its committed checkpoint")
        parsed.append(node_step)
    current = nodes.get(str(step))
    return (current, max(parsed) if parsed else None)


def load_stopped_run(root, *, lock_held=False):
    """Load the last committed checkpoint of each arm under a run lock."""
    if not lock_held:
        raise ValueError("Caller must hold the stopped run .run.lock")
    root = Path(root).resolve()
    report = _json((root / "checks.json").read_bytes(), "checks.json")
    cfg, sources = (report["config"], report["source_hashes"])
    arms = _arms(cfg)
    if set(report.get("variants", {})) != set(arms):
        raise ValueError("Reported arms do not match configuration")
    records = []
    for arm in arms:
        path = root / arm / "checkpoint.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        state = _state(saved, cfg, sources, arm)
        step = state["step"]
        complete = saved.get("complete_cycle")
        if not complete or saved.get("cycle_length", 1) != 1:
            raise ValueError("Checkpoint does not contain a complete joint update")
        progress = report["variants"][arm]
        committed = saved.get("committed_record")
        if not isinstance(committed, dict) or committed.get("step") != step:
            raise ValueError("Checkpoint lacks its committed evaluation record")
        if progress.get("step") != step:
            raise ValueError("Checkpoint and progress report disagree")
        current, last_eval = _evaluations(committed, step)
        records.append(
            dict(
                label=root.name + "/" + arm,
                arm=arm,
                state=state,
                provenance=dict(
                    kind="stopped_run",
                    root=str(root),
                    checkpoint=str(path),
                    checkpoint_sha256=sha256(path),
                    checkpoint_step=step,
                    reported_step=progress.get("step"),
                    reported_status=progress.get("status"),
                    run_reported_status=report.get("status"),
                    commit_evidence="tensor_committed_record",
                    current_state_evaluation=current,
                    last_committed_evaluation_step=last_eval,
                    budget_matched=False,
                ),
            )
        )
    if len({r["state"]["pretrained_sha256"] for r in records}) != 1:
        raise ValueError("Stopped arms have different pretrained identities")
    return (
        records,
        dict(
            kind="stopped_run",
            root=str(root),
            config=cfg,
            source_hashes=sources,
            checks_sha256=sha256(root / "checks.json"),
            saved_steps={r["arm"]: r["state"]["step"] for r in records},
            saved_steps_equal=len({r["state"]["step"] for r in records}) == 1,
            budget_matched=False,
            comparison="Frozen-state comparison at the saved evaluation nodes",
        ),
    )
