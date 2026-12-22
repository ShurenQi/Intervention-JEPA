"""Load completed action predictors and their frozen representation inputs."""

from worldrep.common.io import sha256 as file_sha256
from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import torch

_SHA = re.compile(r"[0-9a-f]{64}\Z")


def validate_sha256(value, description):
    if not isinstance(value, str) or not _SHA.fullmatch(value):
        raise ValueError("Invalid SHA256: " + description)
    return value


def read_json(path):
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate input JSON key: " + key)
            result[key] = value
        return result

    result = json.loads(Path(path).read_text("utf-8"), object_pairs_hook=unique)
    if not isinstance(result, dict):
        raise ValueError("Input JSON must contain an object")
    return result


def regular_path(path, root, directory=False):
    """Resolve a regular experiment input file."""
    root, path = Path(root).resolve(), Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Input escaped its declared workspace")
    if not (path.is_dir() if directory else path.is_file()):
        raise FileNotFoundError(path)
    return path


def representation_inputs_match(current, original):
    """Compare the immutable representation inputs."""
    current, original = copy.deepcopy(current), copy.deepcopy(original)
    for value in (current, original):
        representation = value.get("representation")
        if not isinstance(representation, dict):
            raise ValueError("Missing action-model representation provenance")
        representation.pop("root", None)
    return current == original


@contextmanager
def shared_run_lock(path):
    """Open a completed action run for frozen evaluation."""
    path = Path(path)
    if not path.parent.is_dir():
        raise FileNotFoundError(path.parent)
    if path.is_symlink():
        raise ValueError("Run lock cannot be a symbolic link: " + str(path))
    flags = os.O_RDONLY | os.O_NONBLOCK if os.name == "posix" else os.O_RDWR
    descriptor = os.open(path, flags | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
    with os.fdopen(descriptor, "rb" if os.name == "posix" else "r+b") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise ValueError("Run lock must be a regular file: " + str(path))
        if os.name != "posix" and os.fstat(stream.fileno()).st_size == 0:
            stream.write(b"0")
            stream.flush()
            stream.seek(0)
        try:
            if os.name == "posix":
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)
            else:
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBRLCK, 1)
        except OSError as error:
            raise ValueError("The action training run is active") from error
        try:
            yield
        finally:
            if os.name == "posix":
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            else:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def load_completed(base, root, device, cfg):
    """Load an action predictor and its training representation."""
    from worldrep.common.paths import local_path
    from worldrep.experiments.internal.dynamics.training import load_inputs
    from worldrep.experiments.internal.dynamics.training import data_config
    from worldrep.experiments.internal.dynamics.training import load_frozen
    from worldrep.experiments.internal.dynamics.training import frozen_digest
    from worldrep.models.dynamics import ActionPredictor
    from worldrep.data.controlled.dataset import ControlledImageNet
    from worldrep.experiments.internal.representation.identity import tensor_digest

    root = Path(root).resolve()
    directory = regular_path(
        local_path(cfg["inputs"]["action_outputs"][base]), root, directory=True
    )
    with shared_run_lock(directory / ".run.lock"):
        report_path = regular_path(directory / "checks.json", root)
        report = read_json(report_path)
        action_cfg = report["config"]
        trained_base = cfg["inputs"].get("checkpoint_bases", {}).get(base, base)
        total = action_cfg["budget"]["total_updates"]
        epochs = action_cfg["train"]["epochs"]
        if (
            report.get("status") != "completed"
            or report.get("phase") != "done"
            or not isinstance(report.get("diagnostic_source_hashes"), dict)
            or not report["diagnostic_source_hashes"]
            or total != 320
            or epochs != 10
            or trained_base not in action_cfg["bases"]
        ):
            raise ValueError(
                "Complete the declared 320-update action training before decisions"
            )
        record = report["models"][trained_base]
        component = directory / base
        if not component.is_dir() and trained_base != base:
            component = directory / trained_base
        component = regular_path(component, root, directory=True)
        setup_path = regular_path(component / "setup.pt", root)
        checkpoint_path = regular_path(component / "checkpoint.pt", root)
        evaluation_path = regular_path(
            component / "evaluations" / ("epoch-%03d.json" % epochs), root
        )
        setup = torch.load(setup_path, map_location="cpu", weights_only=True)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        final = read_json(evaluation_path)
        run_sha = validate_sha256(report["run_sha256"], "action run")
        recomputed = hashlib.sha256(
            json.dumps(
                dict(
                    config=action_cfg,
                    inputs=report["inputs"],
                    sources=report["diagnostic_source_hashes"],
                    data=report["data_identity"],
                ),
                sort_keys=True,
            ).encode()
        ).hexdigest()
        if (
            run_sha != recomputed
            or record.get("status") != "completed"
            or record.get("step") != total
            or record.get("epoch") != epochs
            or record.get("frozen_bitwise_unchanged") is not True
            or checkpoint.get("run_sha256") != run_sha
            or checkpoint.get("base") != trained_base
            or checkpoint.get("setup_sha256") != file_sha256(setup_path)
            or checkpoint.get("committed_record") != record
            or final.get("run_sha256") != run_sha
            or final.get("step") != total
            or final.get("training_sequence_sha256")
            != record["training_sequence_sha256"]
        ):
            raise ValueError(
                "Action checkpoint, setup and final evaluation do not share one commit"
            )
        representation_checkpoint = (
            cfg["inputs"].get("representation_checkpoints", {}).get(base)
        )
        if representation_checkpoint is not None:
            from worldrep.experiments.internal.representation.inputs import load_base

            path = regular_path(local_path(representation_checkpoint), root)
            frozen = load_base(
                dict(base_paths={base: str(path)}, seed=action_cfg["seed"]),
                base,
                device,
            )
            origins = [
                value
                for value in report["inputs"].values()
                if isinstance(value, dict)
                and value.get("config") == frozen.cfg
                and value.get("source_hashes")
                == frozen.identity["training_source_hashes"]
                and value.get("checks_sha256") == frozen.identity["checks_sha256"]
                and value.get("saved_steps", {}).get(base) == frozen.identity["step"]
            ]
            if not origins:
                raise ValueError(
                    "Representation does not match the action training origin"
                )
            model, relations, scientific = frozen.model, frozen.relations, frozen.cfg
            base_provenance = dict(frozen.identity, original_training_input=origins[0])
        else:
            loading_cfg = copy.deepcopy(action_cfg)
            representation_output = cfg["inputs"].get("representation_output")
            if representation_output is not None:
                loading_cfg["inputs"]["representation_output"] = str(
                    regular_path(
                        local_path(representation_output), root, directory=True
                    )
                )
            records, metadata = load_inputs(loading_cfg)
            if not representation_inputs_match(metadata, report["inputs"]):
                raise ValueError("The action model's representation input changed")
            source = records[base]
            scientific = data_config(source, action_cfg)
            model, relations = load_frozen(source, scientific, device)
            base_provenance = source["provenance"]
        heads = setup["heads"]
        if frozen_digest(model, relations, heads) != setup["frozen_digest"]:
            raise ValueError("The frozen representation or TRAIN readouts changed")
        predictor = ActionPredictor(model.channels, model.patch_hw).to(device)
        predictor.load_state_dict(checkpoint["predictor"], strict=True)
        predictor.eval().requires_grad_(False)
        relations = relations.to(device)
        readout = heads["balanced_TRAIN_q"][:, :3].detach().clone().to(device)
        dataset = ControlledImageNet(scientific, "dev")
        if dataset.fingerprint != report["data_identity"]["dev_fingerprint"]:
            raise ValueError("Decision originals differ from the action evaluation")
        identity = dict(
            base=base,
            checkpoint_base=trained_base,
            run_sha256=run_sha,
            original_action_config=action_cfg,
            training_source_hashes=report["diagnostic_source_hashes"],
            source_config=scientific,
            protocol=scientific["protocol"],
            dataset_fingerprint=dataset.fingerprint,
            base_provenance=base_provenance,
            predictor_sha256=tensor_digest(predictor.state_dict().items()),
            RGB_readout_sha256=tensor_digest([("q_RGB", readout)]),
            readout="balanced_TRAIN_q RGB columns",
            original_assets_read_only=True,
            weights_updated=False,
            files={
                "checks": dict(path=str(report_path), sha256=file_sha256(report_path)),
                "setup": dict(path=str(setup_path), sha256=file_sha256(setup_path)),
                "checkpoint": dict(
                    path=str(checkpoint_path), sha256=file_sha256(checkpoint_path)
                ),
                "final_evaluation": dict(
                    path=str(evaluation_path), sha256=file_sha256(evaluation_path)
                ),
            },
        )
        return dict(
            model=model,
            relations=relations,
            predictor=predictor,
            readout=readout,
            heads=heads,
            dataset=dataset,
            identity=identity,
        )
