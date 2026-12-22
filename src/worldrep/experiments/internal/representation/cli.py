# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Distributed representation training with a global statistical batch."""
import argparse
from contextlib import ExitStack
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
from worldrep.common.paths import CONFIG_ROOT


def main(argv=None):
    import torch
    import torch.distributed as dist
    from worldrep.experiments.internal.representation.configuration import read_config
    from worldrep.experiments.internal.representation.configuration import (
        updates_until_epoch,
    )
    import worldrep.experiments.internal.representation.distributed as ddp
    from worldrep.common.io import file_lock
    from worldrep.common.paths import local_path

    parser = argparse.ArgumentParser(
        description="LeJEPA plus shared orthogonal intervention relations"
    )
    parser.add_argument("task", choices=["check-data", "prepare", "train", "status"])
    parser.add_argument("--config", default=str(CONFIG_ROOT / "representation.yaml"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--output",
        required=True,
        help="New output directory; never an existing frozen run",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=0,
        help="Maximum NEW global backbone updates; complete training cycles",
    )
    parser.add_argument(
        "--until-epoch",
        type=int,
        help="Stop after EVERY arm reaches this epoch, retaining the complete configured LR/ramp schedule",
    )
    args = parser.parse_args(argv)
    cfg = read_config(args.config)
    if args.output:
        cfg["output"] = str(Path(args.output).resolve())
    root = local_path(cfg["output"])
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if args.steps < 0:
        parser.error("--steps must be a nonnegative update count")
    if args.until_epoch is not None and (args.task != "train" or args.steps):
        parser.error(
            "--until-epoch is only for train and cannot be combined with --steps"
        )
    if workers > 1 and args.task not in ("train", "prepare"):
        parser.error("Only train and prepare use torchrun; inspection uses one process")
    if workers > min(cfg["train"]["batch_size"], cfg["train"]["calibration_originals"]):
        parser.error(
            "Every rank needs an original in both the training and R statistical batches"
        )
    if args.task in ("check-data", "status"):
        device = torch.device("cpu")
    elif args.device == "auto":
        device = (
            torch.device("cuda", local_rank)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
    else:
        device = torch.device(args.device)
    if workers > 1 and device.type == "cuda":
        device = torch.device("cuda", local_rank)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if workers > 1:
        if device.type == "cuda" and (not dist.is_nccl_available()):
            parser.error("GPU DDP requires Linux PyTorch with NCCL")
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo",
            timeout=timedelta(hours=2),
            **{"device_id": device} if device.type == "cuda" else {},
        )
    torch.set_num_threads(4)
    try:
        from worldrep.experiments.internal.representation.training import prepare
        from worldrep.experiments.internal.representation.training import train
        from worldrep.experiments.internal.representation.training import validate_data

        if args.task == "check-data":
            from worldrep.models.vision import load_pretrained

            data = validate_data(cfg)
            model, manifest = load_pretrained(cfg, device)
            print(
                json.dumps(
                    dict(
                        data=data,
                        pretrained_sha256=manifest["sha256"],
                        strict_E_and_projector="passed",
                        output_directory=str(root),
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        if args.task == "status":
            report = json.loads((root / "checks.json").read_text("utf-8"))
            print(
                json.dumps(
                    dict(
                        status=report["status"],
                        distributed=report.get("distributed"),
                        budget=cfg.get("budget"),
                        arms={
                            a: dict(
                                step=v["step"],
                                status=v["status"],
                                nodes=list(v["nodes"]),
                            )
                            for a, v in report["variants"].items()
                        },
                    ),
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return
        with ExitStack() as stack:
            lock_error = None
            if ddp.leader():
                try:
                    stack.enter_context(file_lock(root / ".run.lock"))
                except (OSError, ValueError) as error:
                    lock_error = str(error)
            lock_error = ddp.broadcast(lock_error)
            if lock_error:
                raise ValueError(lock_error)
            if args.task == "prepare":
                if cfg.get("common_initialization"):
                    from worldrep.experiments.internal.representation.ablation import (
                        import_common_setup,
                    )

                    ddp.leader_call(import_common_setup, cfg, world_size=workers)
                else:
                    if cfg["train"]["variants"] == ["anchor"]:
                        parser.error(
                            "Standalone anchor must import its audited common setup"
                        )
                    prepare(cfg, device)
            else:
                needs_preparation = ddp.broadcast(
                    not (root / "setup.pt").exists() if ddp.leader() else None
                )
                if needs_preparation:
                    if cfg.get("common_initialization"):
                        from worldrep.experiments.internal.representation.ablation import (
                            import_common_setup,
                        )

                        ddp.leader_call(import_common_setup, cfg, world_size=workers)
                    else:
                        if cfg["train"]["variants"] == ["anchor"]:
                            parser.error(
                                "Standalone anchor must import its audited common setup"
                            )
                        prepare(cfg, device)
                if ddp.active():
                    dist.barrier()
                budget = args.steps
                if args.until_epoch is not None:
                    capped = None
                    if ddp.leader():
                        try:
                            committed = {}
                            for arm in cfg["train"]["variants"]:
                                checkpoint = root / arm / "checkpoint.pt"
                                if checkpoint.exists():
                                    saved = torch.load(
                                        checkpoint,
                                        map_location="cpu",
                                        weights_only=True,
                                    )
                                    committed[arm] = saved["step"]
                                    del saved
                                else:
                                    committed[arm] = 0
                            capped = dict(
                                budget=updates_until_epoch(
                                    cfg, args.until_epoch, committed
                                )
                            )
                        except (ValueError, KeyError, OSError) as error:
                            capped = dict(error=str(error))
                    capped = ddp.broadcast(capped)
                    if "error" in capped:
                        raise ValueError(capped["error"])
                    budget = capped["budget"]
                    if budget == 0:
                        if ddp.leader():
                            print(
                                "Every arm has already reached epoch",
                                args.until_epoch,
                                flush=True,
                            )
                        return
                    if ddp.leader():
                        print(
                            "Execution cap: every arm through epoch %d; original %d-epoch LR/ramp horizon preserved"
                            % (args.until_epoch, cfg["train"]["epochs"]),
                            flush=True,
                        )
                train(cfg, device, budget=budget, resume=args.resume)
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
