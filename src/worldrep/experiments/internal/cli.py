"""CLI for within-representation controlled visual-world experiments (Section 3.1)."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path

from worldrep.common.paths import CONFIG_ROOT, asset_root

TASKS = {
    "representation": "Train/evaluate Passive JEPA, Anchor Only, and Intervention JEPA (Tables 2-3)",
    "fitonly": "Train/evaluate Fit Only ablation L^(0) + L_fit^(1) (Table 2)",
    "estimation": "Finite-sample operator learnability: e_risk(n) and e_op(n) (Fig. 6, Prop. 4)",
    "dynamics": "Train/evaluate frozen-representation action predictor (Table 5)",
    "decisions": "Single-intervention active counterfactual action selection (Table 6, Thm. 1)",
    "composite": "Composed-intervention active counterfactual action selection (Table 6, Thm. 1)",
}

ALLOWED_ACTIONS = {
    "representation": {"prepare", "train", "evaluate"},
    "fitonly": {"prepare", "train", "evaluate"},
    "dynamics": {"prepare", "train", "evaluate"},
    "estimation": {"evaluate", "summarize"},
    "decisions": {"evaluate", "summarize"},
    "composite": {"evaluate", "summarize"},
}


def parser():
    argument_parser = argparse.ArgumentParser(
        prog="worldrep internal",
        description=__doc__,
    )
    argument_parser.add_argument(
        "task", choices=["list", *TASKS], nargs="?", default="list"
    )
    argument_parser.add_argument(
        "--action",
        choices=["prepare", "train", "evaluate", "summarize"],
        default="evaluate",
    )
    argument_parser.add_argument(
        "--workspace",
        metavar="WORKSPACE",
        default=os.environ.get("WORLDREP_WORKSPACE", str(Path.cwd())),
    )
    argument_parser.add_argument(
        "--data-root", type=Path, help="Directory containing the ImageNet-100 dataset"
    )
    argument_parser.add_argument(
        "--asset-root", default=os.environ.get("WORLDREP_INTERNAL_ASSETS")
    )
    argument_parser.add_argument("--config", type=Path)
    argument_parser.add_argument(
        "--output",
        type=Path,
        help="Output directory below WORKSPACE/outputs",
    )
    argument_parser.add_argument("--device", default="cpu")
    argument_parser.add_argument(
        "--base",
        default="joint",
        choices=["joint", "zero", "anchor", "pretrained"],
        help="Representation arm: joint (Intervention JEPA), zero (Passive JEPA), anchor (Anchor Only)",
    )
    argument_parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Checkpoint path for fixed representation or fitonly evaluation",
    )
    argument_parser.add_argument("--steps", type=int, default=0)
    argument_parser.add_argument("--resume", action="store_true")
    return argument_parser


@contextmanager
def numerical_device(name):
    from datetime import timedelta
    import torch
    import torch.distributed as dist

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    device = torch.device(name)
    if device.type == "cuda":
        device = torch.device("cuda", rank if workers > 1 else device.index or 0)
        torch.cuda.set_device(device)
    owned = workers > 1 and not dist.is_initialized()
    if owned:
        dist.init_process_group(
            "nccl" if device.type == "cuda" else "gloo", timeout=timedelta(hours=2)
        )
    try:
        yield device
    finally:
        if owned:
            dist.destroy_process_group()


def progress(row):
    print(json.dumps(row, ensure_ascii=False, default=str), flush=True)


def main(argv=None):
    argument_parser = parser()
    args = argument_parser.parse_args(argv)
    if args.task == "list":
        print(json.dumps(TASKS, ensure_ascii=False, indent=2))
        return TASKS

    permitted = ALLOWED_ACTIONS[args.task]
    if args.action not in permitted:
        argument_parser.error(args.task + " supports " + ", ".join(sorted(permitted)))
    if args.steps < 0:
        argument_parser.error("--steps must be nonnegative")
    if args.steps and (
        args.action != "train"
        or args.task not in ("representation", "fitonly", "dynamics")
    ):
        argument_parser.error(
            "--steps supports representation, fitonly, and dynamics training only"
        )
    if args.checkpoint and (
        args.action != "evaluate" or args.task not in ("representation", "fitonly")
    ):
        argument_parser.error(
            "--checkpoint is supported only for representation or fitonly evaluation"
        )

    root = Path(args.workspace).resolve()
    os.environ["WORLDREP_WORKSPACE"] = str(root)
    if args.data_root:
        os.environ["WORLDREP_DATA_ROOT"] = str(args.data_root.resolve())
    if args.asset_root:
        os.environ["WORLDREP_INTERNAL_ASSETS"] = str(Path(args.asset_root).resolve())

    if args.output is None:
        argument_parser.error("An explicit --output directory is required")
    output = args.output.resolve()
    if not output.is_relative_to(root / "outputs"):
        argument_parser.error("--output must reside below --workspace/outputs")

    if args.task == "representation" and args.action != "evaluate":
        from worldrep.experiments.internal.representation.cli import (
            main as representation_cli,
        )

        cfg = args.config or CONFIG_ROOT / "representation.yaml"
        command = [
            args.action,
            "--config",
            str(cfg),
            "--device",
            args.device,
            "--output",
            str(output),
            "--steps",
            str(args.steps),
        ]
        if args.resume:
            command.append("--resume")
        return representation_cli(command)

    with numerical_device(args.device) as device:
        import torch

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_num_threads(int(os.environ.get("WORLDREP_CPU_THREADS", "4")))

        if args.action == "evaluate" and args.task in (
            "representation",
            "fitonly",
            "dynamics",
        ):
            from worldrep.experiments.internal import evaluation

            output.mkdir(parents=True, exist_ok=True)
            if args.task in ("representation", "fitonly"):
                default = (
                    root
                    / "outputs/worldrep/representation-fitonly/fitonly/checkpoint.pt"
                    if args.task == "fitonly"
                    else root
                    / "outputs/worldrep"
                    / (
                        "representation-anchor"
                        if args.base == "anchor"
                        else "representation"
                    )
                    / args.base
                    / "checkpoint.pt"
                )
                return evaluation.representation(
                    args.checkpoint or default, output, device
                )
            cfg = None
            if args.config:
                import yaml

                text = args.config.read_text("utf-8")
                cfg = (
                    json.loads(text)
                    if args.config.suffix == ".json"
                    else yaml.safe_load(text)
                )
            return evaluation.dynamics(
                args.base, root, output, device, progress, cfg=cfg
            )

        if args.task == "fitonly":
            from worldrep.experiments.internal.representation import distributed as ddp
            from worldrep.experiments.internal.representation.configuration import (
                read_config,
            )
            from worldrep.experiments.internal.representation.fitonly import (
                import_common_setup,
                run_fitonly,
            )

            cfg = read_config(args.config or CONFIG_ROOT / "fitonly.json")
            cfg["output"] = str(output)
            if args.action == "prepare":
                return ddp.leader_call(import_common_setup, cfg, ddp.size())
            if not (output / "setup.pt").is_file():
                ddp.leader_call(import_common_setup, cfg, ddp.size())
            if ddp.active():
                torch.distributed.barrier()
            return run_fitonly(cfg, device, resume=args.resume, steps=args.steps)

        if args.task == "dynamics":
            from worldrep.experiments.internal.dynamics.training import read_config, run

            cfg = read_config(args.config or CONFIG_ROOT / "dynamics.yaml")
            cfg["output"] = str(output)
            return run(
                cfg,
                device,
                resume=args.resume,
                max_steps=args.steps,
                audit_only=args.action == "prepare",
            )

        if args.task in ("decisions", "composite"):
            if args.task == "decisions":
                from worldrep.experiments.internal.decisions import evaluation as task
                from worldrep.experiments.internal.decisions.inputs import (
                    load_completed,
                )

                cfg = json.loads(
                    (args.config or CONFIG_ROOT / "decisions.json").read_text(
                        encoding="utf-8"
                    )
                )
                payload = load_completed(args.base, root, device, cfg)
            else:
                from worldrep.experiments.internal.decisions import composite as task

                cfg = task.read_config(args.config)
                payload = task.load_payload(args.base, root, device, cfg)
            if args.action == "summarize":
                return task.summarize(output, cfg)
            return task.run(cfg, args.base, payload, output, device, progress)

        # estimation: Fig. 6 finite-sample operator learnability
        from worldrep.experiments.internal.analysis.measurements import (
            estimation as module,
        )

        cfg = (
            module.configuration(json.loads(args.config.read_text(encoding="utf-8")))
            if args.config
            else module.configuration()
        )
        if args.action == "summarize":
            return module.summarize(output, cfg)
        return module.collect(
            root, asset_root(), output, device, args.base, progress, config=cfg
        )
