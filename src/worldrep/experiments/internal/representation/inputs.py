"""Load frozen representations and construct controlled prediction queries."""

from worldrep.common.io import sha256 as file_sha256
from contextlib import contextmanager
from dataclasses import dataclass
import copy
import hashlib
import json
import os
from pathlib import Path
import stat

import torch

from worldrep.data.controlled.dataset import ControlledImageNet
from worldrep.common.paths import local_path
from worldrep.common.io import file_lock


def tensor_digest(named_tensors):
    value = hashlib.sha256()
    for name, tensor in sorted(named_tensors, key=lambda item: item[0]):
        tensor = tensor.detach().cpu().contiguous()
        value.update(name.encode())
        value.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        value.update(tensor.numpy().tobytes())
    return value.hexdigest()


@dataclass
class FrozenBase:
    name: str
    model: torch.nn.Module
    relations: torch.Tensor
    cfg: dict
    train: object
    dev: object
    identity: dict
    head_state: dict


def validate_checkpoint_reference(identity, checkpoint):
    """Validate the checkpoint specified for this measurement."""
    checkpoint = local_path(checkpoint)
    if Path(identity["checkpoint"]).resolve() != checkpoint or identity[
        "checkpoint_sha256"
    ] != file_sha256(checkpoint):
        raise ValueError(
            "Frozen measurement inputs use another representation checkpoint"
        )
    return checkpoint


def validate_base_state(saved, name):
    required = (
        "config",
        "model",
        "head",
        "relations",
        "variant",
        "step",
        "source_hashes",
        "pretrained_sha256",
    )
    if not isinstance(saved, dict) or any(key not in saved for key in required):
        raise ValueError("Incomplete frozen checkpoint")
    cfg = saved["config"]
    if saved["variant"] != name or name not in ("joint", "zero", "anchor"):
        raise ValueError("Frozen checkpoint arm differs")
    if (
        cfg["protocol"].get("family") != "rotation-mirror-v1"
        or cfg["relation"].get("carrier_layer") != 6
    ):
        raise ValueError("Require the completed block6 rotation-mirror bases")
    expected = cfg["train"].get("steps")
    if (
        not saved.get("complete_cycle")
        or saved.get("cycle_length") != 1
        or not isinstance(expected, int)
        or saved["step"] != expected
        or cfg["train"].get("epochs") != 100
    ):
        raise ValueError("Require the complete 100-epoch frozen base")
    if saved.get("training_complete") is False:
        raise ValueError("Checkpoint is not complete")
    if (
        not isinstance(saved["source_hashes"], dict)
        or not saved["source_hashes"]
        or not saved["model"]
        or not saved["head"]
    ):
        raise ValueError("Missing base provenance/state")
    R = saved["relations"]
    if (
        not isinstance(R, torch.Tensor)
        or R.shape != (4, 384, 384)
        or not torch.isfinite(R).all()
    ):
        raise ValueError("Invalid frozen relation matrices")
    identity = torch.eye(384, dtype=R.dtype, device=R.device)[None]
    if not torch.allclose(
        R.transpose(1, 2) @ R, identity.expand_as(R), atol=3e-4, rtol=3e-4
    ):
        raise ValueError("Frozen relations lost orthogonality")


@contextmanager
def shared_base_lock(path):
    """Open a frozen representation for concurrent readers."""
    path = Path(path)
    if not path.parent.is_dir():
        raise FileNotFoundError(path.parent)
    if path.is_symlink():
        raise ValueError("Run lock cannot be a symbolic link: " + str(path))
    if os.name == "nt":
        with file_lock(path):
            yield
        return
    import fcntl

    descriptor = os.open(
        path, os.O_RDONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600
    )
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Run lock must be a regular file: " + str(path))
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("Original training run is active: " + str(path)) from error
        try:
            yield
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def load_base(cfg, name, device):
    """Load a completed representation and its recorded identities."""
    from worldrep.models.vision import LeJEPAVisionEncoder

    path = local_path(cfg["base_paths"][name])
    root = path.parent.parent
    with shared_base_lock(root / ".run.lock"):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        validate_base_state(saved, name)
        report = json.loads((root / "checks.json").read_text("utf-8"))
        if (
            report.get("config") != saved["config"]
            or report.get("source_hashes") != saved["source_hashes"]
        ):
            raise ValueError(
                "Checkpoint config/source differs from its original report"
            )
        progress = report.get("variants", {}).get(name, {})
        if (
            progress.get("step") != saved["step"]
            or progress.get("status") != "completed"
        ):
            raise ValueError("Original report does not confirm completed base")
        if str(saved["step"]) not in progress.get("nodes", {}):
            raise ValueError("Completed base has no final evaluation node")
        committed = saved.get("committed_record")
        if committed is not None and (
            committed.get("step") != saved["step"]
            or str(saved["step"]) not in committed.get("nodes", {})
        ):
            raise ValueError("Tensor commit does not include its final evaluation")
        checkpoint_sha = file_sha256(path)
        checks_sha = file_sha256(root / "checks.json")
    scientific = copy.deepcopy(saved["config"])
    model = LeJEPAVisionEncoder(carrier_layer=6)
    model.load_state_dict(saved["model"], strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval().to(device)
    R = saved["relations"].detach().clone().to(device)
    R.requires_grad_(False)
    data_cfg = copy.deepcopy(scientific)
    data_cfg["seed"] = cfg["seed"]
    train, dev = ControlledImageNet(data_cfg, "train"), ControlledImageNet(
        data_cfg, "dev"
    )
    identity = dict(
        name=name,
        checkpoint=str(path),
        checkpoint_sha256=checkpoint_sha,
        checks_sha256=checks_sha,
        step=saved["step"],
        epochs=100,
        carrier_layer=6,
        protocol=scientific["protocol"],
        data_fingerprint=train.fingerprint,
        encoder_sha256=tensor_digest(model.state_dict().items()),
        relations_sha256=tensor_digest([("relations", R)]),
        checkpoint_head_sha256=tensor_digest(saved["head"].items()),
        pretrained_sha256=saved["pretrained_sha256"],
        training_source_hashes=saved["source_hashes"],
    )
    return FrozenBase(
        name,
        model,
        R,
        scientific,
        train,
        dev,
        identity,
        saved["head"],
    )


def frozen_digest(base):
    return tensor_digest(
        list(base.model.state_dict().items())
        + [("relations", base.relations)]
        + [("checkpoint_head." + key, value) for key, value in base.head_state.items()]
    )
