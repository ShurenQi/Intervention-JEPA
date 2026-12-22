"""CLI for cross-representation Platonic consistency experiments (Section 3.2)."""

import argparse
import copy
import json
import os
from pathlib import Path

from worldrep.common.io import read_json, write_json

TASKS = {
    "prepare": "Construct matched red/blue intervention pairs and splits from COCO",
    "pretrain": "Pretrain 33M/109M text JEPA (L^(0)) on Recap-DataComp-1B",
    "train": "Post-train text encoder with L^(0) or Intervention JEPA (L^(0)+L_fit^(1)+L_nd^(1))",
    "prepare-features": "Extract frozen vision/text benchmark feature caches",
    "encode": "Encode benchmark texts with a trained checkpoint",
    "verify-features": "Verify extracted feature tensors against declared hashes",
    "fit-map": "Fit unpaired Wasserstein-Procrustes orthogonal map W_* on disjoint COCO pools",
    "score-coco": "Evaluate COCO FOSCTTM and zero-shot classification (Table 7, Fig. 13a)",
    "score-flickr": "Evaluate Flickr30k transfer, retrieval, and filtered OOD splits (Tables 8-9, Fig. 13b-c)",
    "caption-train": "Train frozen-feature text-only caption decoder for Flickr30k (Table 8)",
    "caption-evaluate": "Evaluate zero-shot image-to-caption generation via fixed W_* (Table 8)",
    "wit": "Evaluate WIT-1024 cross-modal 10-NN neighborhood overlap",
    "literature": "Load published comparison reference rows",
}


def configuration(path, case=None):
    value = copy.deepcopy(path) if isinstance(path, dict) else read_json(path)
    if not value:
        raise ValueError("Missing task configuration")
    if value.get("cases"):
        if case not in value["cases"]:
            raise ValueError("Choose one configured case: " + ", ".join(value["cases"]))
        selected = value["cases"][case]
        for key in ("recipe", "inputs", "metadata"):
            value[key] = dict(value.get(key, {}), **selected.get(key, {}))
        value["metadata"]["case"] = case
    value.pop("cases", None)
    return value


def execute(task, config, root, output, device=None, stop_after=None):
    if task == "caption-train":
        from worldrep.experiments.external.caption import validate_stop_after

        validate_stop_after(stop_after)
    from worldrep.models.upstream import context

    recipe = dict(config.get("recipe", {}))
    inputs = config.get("inputs", {})
    output = Path(output)
    if task == "prepare":
        from worldrep.data.preparation import prepare

        with context(root, config.get("upstream")):
            return prepare(root, recipe, inputs, output)
    if task == "literature":
        from worldrep.experiments.external.evaluation import published_references

        return published_references(root, inputs, output)
    if task == "pretrain":
        from worldrep.experiments.external.pretraining import launch

        return launch(
            root,
            recipe,
            output,
            resume=inputs.get("resume"),
            stop_after=stop_after,
            upstream=config.get("upstream"),
        )
    if task == "train":
        from worldrep.experiments.external.posttraining import train

        with context(root, config.get("upstream")):
            return train(
                root,
                recipe,
                inputs,
                output,
                device=device or recipe.get("device", "cuda"),
                stop_after=stop_after,
                progress=lambda row: print(json.dumps(row), flush=True),
            )
    with context(root, config.get("upstream")) as (pf, provenance):
        if task == "prepare-features":
            from worldrep.experiments.external.features import prepare

            return prepare(
                root, recipe, inputs, output, device or recipe.get("device", "cpu")
            )
        if task in ("encode", "verify-features"):
            from worldrep.experiments.external.features import encode_text

            return encode_text(
                task, root, recipe, inputs, output, device, pf, provenance
            )
        if task == "fit-map":
            from worldrep.experiments.external.evaluation import fit_map_from_inputs

            return fit_map_from_inputs(root, recipe, inputs, output)
        if task == "score-coco":
            from worldrep.experiments.external.evaluation import evaluate_coco

            return evaluate_coco(root, recipe, inputs, output, device, pf)
        if task == "score-flickr":
            from worldrep.experiments.external.evaluation import evaluate_flickr

            return evaluate_flickr(root, recipe, inputs, output, device)
        if task == "caption-train":
            from worldrep.experiments.external.caption import train_from_inputs

            return train_from_inputs(
                root, recipe, inputs, output, device, stop_after, pf
            )
        if task == "caption-evaluate":
            from worldrep.experiments.external.caption import evaluate_from_inputs

            return evaluate_from_inputs(root, recipe, inputs, output, device)
        if task == "wit":
            from worldrep.experiments.external.evaluation import evaluate_wit

            return evaluate_wit(root, recipe, inputs, output, device)
    raise ValueError("Unknown external task: " + task)


def run(task, config, root, output, device=None, stop_after=None):
    """Execute one cross-modal experiment task and record metadata."""
    root = Path(root).resolve()
    output = Path(output)
    output = (output if output.is_absolute() else root / output).resolve()
    result = execute(task, config, root, output, device, stop_after)
    if isinstance(result, dict) and config.get("metadata"):
        result["metadata"] = dict(config["metadata"])
        destination = (
            Path(output) / "summary.json"
            if Path(output).is_dir()
            else Path(output).with_suffix(".json")
        )
        if destination.is_file():
            write_json(destination, result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="worldrep external", description=__doc__)
    parser.add_argument("task", choices=["list", *TASKS], nargs="?", default="list")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--case")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path(os.environ.get("WORLDREP_WORKSPACE", Path.cwd())),
    )
    parser.add_argument(
        "--upstream",
        type=Path,
        help="Optional local checkout of galilai-group/prh-proof",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args(argv)
    if args.task == "list":
        print(json.dumps(TASKS, ensure_ascii=False, indent=2))
        return 0
    if args.config is None or args.output is None:
        parser.error("--config and --output are required for task " + args.task)
    config = configuration(args.config, args.case)
    if args.upstream:
        config["upstream"] = str(args.upstream.resolve())
    result = run(
        args.task, config, args.workspace, args.output, args.device, args.stop_after
    )
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
