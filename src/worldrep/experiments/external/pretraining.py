"""Text JEPA and next-token pretraining at recorded sample budgets."""

import os
import sys
import subprocess
import importlib
from pathlib import Path
from functools import wraps
from worldrep.common.paths import PROJECT_ROOT
import torch
from torch.utils.checkpoint import checkpoint

GIB = 1024**3
CAP_GIB = 10
HEADROOM_GIB = 6
TOKEN_ROWS = 128


def install_initialization(training_module):
    """Initialize model parameters from the declared training seed."""
    build_networks = training_module.build_networks

    @wraps(build_networks)
    def build_networks_with_seed(args, tokenizer):
        torch.manual_seed(args.seed)
        return build_networks(args, tokenizer)

    training_module.build_networks = build_networks_with_seed


def encode_recomputed(encode, tokens, rows=TOKEN_ROWS):
    """Recompute token chunks during backward while preserving their random states."""

    def encode_compact(chunk):
        return encode(chunk).contiguous()

    return torch.cat(
        [
            checkpoint(
                encode_compact, chunk, use_reentrant=False, preserve_rng_state=True
            )
            for chunk in tokens.split(rows, dim=0)
        ],
        dim=0,
    )


def require_memory(rank):
    free, total = torch.cuda.mem_get_info(rank)
    budget = free + torch.cuda.memory_reserved(rank)
    if budget < (CAP_GIB + HEADROOM_GIB) * GIB:
        raise RuntimeError(f"rank={rank} available={budget/GIB:.2f} GiB; need 16 GiB")
    return total


def install_recompute(training_module, rank):
    """Use activation recomputation for the fixed eight-rank 109M recipe."""
    build_networks = training_module.build_networks

    @wraps(build_networks)
    def build_networks_with_recompute(args, tokenizer):
        require_memory(rank)
        if (
            args.devices,
            args.nodes,
            args.batch_size,
            args.arch,
            args.modality,
            args.objective,
        ) != (8, 1, 256, "base", "text", "lejepa"):
            raise ValueError(
                "Use the native eight-rank 109M recipe with a 256-example local batch"
            )
        nets, forward, dim = build_networks(args, tokenizer)
        model = nets["model"]
        backbone = model.backbone
        encode = backbone.forward
        first_training_forward = True

        @wraps(encode)
        def chunked_encode(tokens):
            if backbone.training and torch.is_grad_enabled():
                return encode_recomputed(encode, tokens)
            return encode(tokens)

        @wraps(forward)
        def guarded_forward(*forward_args, **forward_kwargs):
            nonlocal first_training_forward
            if model.training and first_training_forward:
                try:
                    require_memory(rank)
                except RuntimeError as exc:
                    print(f"GPU admission before first update: {exc}", flush=True)
                    os._exit(76)
                first_training_forward = False
            try:
                return forward(*forward_args, **forward_kwargs)
            except RuntimeError as exc:
                if "out of memory" not in str(exc).lower():
                    raise
                print(f"rank={rank} OOM: {exc}", flush=True)
                os._exit(75)

        backbone.forward = chunked_encode
        return nets, guarded_forward, dim

    training_module.build_networks = build_networks_with_recompute


def capture_callback(folder, steps, batch_size, stop_after=None):
    from lightning.pytorch.callbacks import Callback

    class Capture(Callback):
        def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
            step = trainer.global_step
            from worldrep.common.runtime import binding
            from worldrep.common.io import write_json as write

            if step in steps:
                path = Path(folder) / "snapshots" / f"samples-{step*batch_size}.ckpt"
                path.parent.mkdir(parents=True, exist_ok=True)
                trainer.save_checkpoint(str(path))
                if trainer.is_global_zero:
                    write(
                        path.with_suffix(".json"),
                        dict(
                            binding(path),
                            global_step=step,
                            training_samples_seen=step * batch_size,
                        ),
                    )
            if stop_after is not None and step >= stop_after:
                trainer.should_stop = True

        def on_train_end(self, trainer, pl_module):
            from worldrep.common.runtime import binding
            from worldrep.common.io import write_json as write

            path = Path(folder) / "last.ckpt"
            path.parent.mkdir(parents=True, exist_ok=True)
            trainer.save_checkpoint(str(path))
            if trainer.is_global_zero:
                write(
                    Path(folder) / "summary.json",
                    dict(
                        state=(
                            "paused"
                            if stop_after is not None
                            and trainer.global_step >= stop_after
                            and trainer.global_step < trainer.estimated_stepping_batches
                            else "completed"
                        ),
                        checkpoint=binding(path),
                        global_step=trainer.global_step,
                        training_samples_seen=trainer.global_step * batch_size,
                    ),
                )

    return Capture()


def validate_recap(folder, count, manifest_path=None):
    """Verify selected Recap shards against the data manifest."""
    from worldrep.common.io import read_json
    from worldrep.common.io import sha256
    from worldrep.common.runtime import binding

    manifest_path = Path(manifest_path or PROJECT_ROOT / "configs/data/recap.json")
    manifest = read_json(manifest_path)
    rows = manifest.get("files", [])
    names = [f"train-{index:05d}-of-04627.parquet" for index in range(4627)]
    if (
        manifest.get("schema") != "worldrep.recap-content-v1"
        or manifest.get("file_count") != 4627
        or [row.get("name") for row in rows] != names
        or not 0 < count <= len(rows)
    ):
        raise ValueError(
            "Require the original 4627-shard Recap content manifest: "
            + str(manifest_path)
        )
    files = sorted((Path(folder) / "data/train_data").glob("train-*.parquet"))[:count]
    if [path.name for path in files] != names[:count]:
        raise ValueError(
            "The selected Recap shard names differ from the published data"
        )
    total = 0
    for path, row in zip(files, rows):
        before = path.stat()
        if before.st_size != row["bytes"] or sha256(path) != row["sha256"]:
            raise ValueError(
                "Recap shard content differs from the published data: " + path.name
            )
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (
            after.st_size,
            after.st_mtime_ns,
            after.st_ino,
        ):
            raise ValueError("Recap shard changed during validation: " + path.name)
        total += after.st_size
    return dict(
        manifest=binding(manifest_path),
        file_count=count,
        total_bytes=total,
        first=names[0],
        last=names[count - 1],
    )


def launch(root, config, output, *, resume=None, stop_after=None, upstream=None):
    if stop_after is not None and (
        isinstance(stop_after, bool)
        or not isinstance(stop_after, int)
        or stop_after < 1
    ):
        raise ValueError("Pretraining stop_after must be a positive update count")
    from worldrep.models.upstream import environment
    from worldrep.models.upstream import verify_prh_source
    from worldrep.models.upstream import source_root
    from worldrep.common.runtime import offline_mode

    source = source_root(root, upstream)
    verify_prh_source(source)
    environment_values = environment(root)
    for key, value in config.get("environment", {}).items():
        if key.startswith(("PRH_", "HF_")) and key in os.environ:
            continue
        if key.startswith(("PRH_", "HF_")) or key == "TMPDIR":
            path = Path(value)
            value = Path(path if path.is_absolute() else Path(root) / path)
        environment_values[key] = str(value)
    Path(environment_values["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **environment_values)
    if offline_mode():
        env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    args = list(config["arguments"]) + [
        "--cache-dir",
        str(Path(output).resolve() / "cache"),
    ]
    if "--data" in args:
        data_checks = []
        for item in args[args.index("--data") + 1].split("+"):
            kind, _, number = item.partition(":")
            if kind.startswith("recaptext"):
                if not number.isdigit():
                    raise ValueError(
                        "Recap recipe requires "
                        + number
                        + " source parquet files under "
                        + env["PRH_RECAP"]
                    )
                data_checks.append(validate_recap(env["PRH_RECAP"], int(number)))
        if data_checks:
            from worldrep.common.io import write_json

            write_json(Path(output) / "data-identity.json", dict(recap=data_checks))
    if resume:
        from worldrep.data.records import checked_path

        args += ["--resume", str(checked_path(resume, root))]
    worker = [
        sys.executable,
        "-m",
        "worldrep.experiments.external.pretraining",
        "--worker",
        "--source",
        str(source),
        "--output",
        str(Path(output).resolve()),
        "--global-batch",
        str(config["global_batch"]),
    ]
    if stop_after is not None:
        worker += ["--stop-after", str(stop_after)]
    if config.get("snapshot_steps"):
        worker += ["--snapshot-steps", ",".join(map(str, config["snapshot_steps"]))]
    if config.get("backend") in ("native-eight-rank", "native-eight-rank-recompute"):
        recompute = (
            ["--recompute"]
            if config["backend"] == "native-eight-rank-recompute"
            else []
        )
        command = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=8",
            "--max-restarts=0",
            "--monitor-interval=.5",
            "-m",
            "worldrep.experiments.external.pretraining",
            *worker[3:],
            *recompute,
            "--",
            *args,
        ]
    elif config.get("backend") == "native":
        command = [*worker, "--", *args]
    else:
        raise ValueError("Unknown pretraining execution backend")
    subprocess.run(command, cwd=source, env=env, check=True)
    from worldrep.common.io import read_json

    return read_json(Path(output) / "summary.json")


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-steps", default="")
    parser.add_argument("--global-batch", type=int, required=True)
    parser.add_argument("--stop-after", type=int)
    parser.add_argument("--recompute", action="store_true")
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.recompute:
        rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(rank)
        total = require_memory(rank)
        torch.cuda.set_per_process_memory_fraction(CAP_GIB * GIB / total, rank)
    from worldrep.models.upstream import prh_modules

    with prh_modules(args.source):
        training_module = importlib.import_module("train")
        install_initialization(training_module)
        if args.recompute:
            install_recompute(training_module, rank)
        manager = training_module.spt.Manager

        def manager_with_snapshots(*, trainer, **kwargs):
            callback = dict(
                _target_="worldrep.experiments.external.pretraining.capture_callback",
                folder=str(args.output),
                steps=[int(x) for x in args.snapshot_steps.split(",") if x],
                batch_size=args.global_batch,
                stop_after=args.stop_after,
            )
            return manager(
                trainer=dict(trainer, callbacks=[*trainer["callbacks"], callback]),
                **kwargs,
            )

        training_module.spt.Manager = manager_with_snapshots
        arguments = (
            args.arguments[1:] if args.arguments[:1] == ["--"] else args.arguments
        )
        try:
            training_module.main(arguments)
        finally:
            training_module.spt.Manager = manager


if __name__ == "__main__":
    main()
