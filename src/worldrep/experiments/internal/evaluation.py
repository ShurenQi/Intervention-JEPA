"""Evaluate trained visual-world representations and frozen-base action models."""

import json
from pathlib import Path

from worldrep.common.io import sha256, write_json
from worldrep.common.paths import CONFIG_ROOT


def _checkpoint(path):
    import torch

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            "Fixed evaluation requires a trained checkpoint: " + str(path)
        )
    return torch.load(path, map_location="cpu", weights_only=True)


def representation(checkpoint, output, device):
    """Evaluate a trained visual representation on primitive and composite paths (Tables 2-3)."""
    import torch
    from worldrep.experiments.internal.representation.evaluation import evaluate
    from worldrep.methods.vision.objectives import LossWeights
    from worldrep.models.readouts import OutcomeHead
    from worldrep.models.vision import LeJEPAVisionEncoder

    saved = _checkpoint(checkpoint)
    cfg = saved["config"]
    model = LeJEPAVisionEncoder(carrier_layer=cfg["relation"]["carrier_layer"]).to(
        device
    )
    model.load_state_dict(saved["model"], strict=True)
    head = OutcomeHead(model.channels).to(device)
    head.load_state_dict(saved["head"], strict=True)
    model.eval().requires_grad_(False)
    head.eval().requires_grad_(False)
    with torch.no_grad():
        result = evaluate(
            model,
            head,
            saved["relations"].to(device),
            LossWeights(0, 0, 0),
            cfg,
            device,
        )
    payload = dict(
        checkpoint_sha256=sha256(checkpoint),
        step=saved["step"],
        variant=saved["variant"],
        evaluation=result,
    )
    write_json(Path(output) / "evaluation.json", payload)
    return payload


def dynamics(base, root, output, device, progress, cfg=None):
    """Evaluate a frozen-base action predictor on counterfactual pathways (Table 5)."""
    from worldrep.experiments.internal.decisions.inputs import load_completed
    from worldrep.experiments.internal.dynamics.evaluation import evaluate_actions
    from worldrep.experiments.internal.metrics import choose_indices

    if cfg is None:
        cfg = json.loads((CONFIG_ROOT / "decisions.json").read_text(encoding="utf-8"))
    payload = load_completed(base, root, device, cfg)
    action_cfg = payload["identity"]["original_action_config"]
    indices = choose_indices(
        payload["dataset"],
        action_cfg["data"]["dev_originals"],
        action_cfg["seed"] + 1709,
    )
    progress(dict(phase="recompute_actions", base=base, originals=len(indices)))
    result = evaluate_actions(
        payload["model"],
        payload["predictor"],
        payload["relations"],
        payload["heads"],
        payload["dataset"],
        indices,
        device,
    )
    write_json(
        Path(output) / "evaluation.json",
        dict(identity=payload["identity"], evaluation=result),
    )
    return result
