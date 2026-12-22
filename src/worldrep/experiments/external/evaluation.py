"""COCO consistency, Flickr retrieval and WIT neighborhood agreement."""

from pathlib import Path
from worldrep.common.io import write_json
from worldrep.common.runtime import binding
from worldrep.data.features import load_rows, feature_rows
from statistics import mean, stdev
import numpy as np


def _summary_stats(values):
    arr = np.asarray(values, dtype=np.float64)
    return dict(
        mean=float(mean(values)),
        sample_sd=(float(stdev(values)) if len(values) > 1 else None),
        min=float(arr.min()),
        q25=float(np.quantile(arr, 0.25)),
        q75=float(np.quantile(arr, 0.75)),
        max=float(arr.max()),
        runs=len(values),
    )


def score(torch, mapping, x, y, groups):
    similarity = mapping.similarity(x, y)
    if not torch.isfinite(similarity).all():
        raise ValueError("Nonfinite similarity on Flickr30k")
    metrics = {}
    for group, queries in groups.items():
        gallery = (
            groups["full"]
            if group == "full"
            else groups["without_known_coco_train_overlap"]
        )
        if not queries or len(gallery) < 2:
            metrics[group] = dict(
                queries=len(queries), candidates=len(gallery), r1=None, foscttm=None
            )
            continue
        true = similarity.diag()[queries, None]
        keys = similarity[queries][:, gallery]
        greater = (keys > true).sum(dim=1)
        tied = (keys == true).sum(dim=1) - 1
        metrics[group] = dict(
            queries=len(queries),
            candidates=len(gallery),
            r1=(greater + tied == 0).double().mean().item(),
            foscttm=((greater + 0.5 * tied).double() / (len(gallery) - 1))
            .mean()
            .item(),
        )
    return metrics


def fit_map(root, vision, text, seed, output, *, workers=8, kind="unpaired"):
    from prh import pairfree as pf

    x, y = feature_rows(vision, root), feature_rows(text, root)
    if len(x) != len(y):
        raise ValueError("Disjoint unpaired pools must have equal row counts")
    if kind == "unpaired":
        mapping = pf.fit(x, y, seed, 0, False, workers)
    elif kind == "procrustes":
        import torch

        mapping = pf.procrustes(x, y, torch.arange(len(x)))
    else:
        raise ValueError("Unknown mapping supervision: " + kind)
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    mapping.save(
        path,
        bench="coco2014",
        text="explicit-frozen-features",
        pairs=0 if kind == "unpaired" else len(x),
        seed=seed,
    )
    return dict(
        state="completed",
        solver_seed=seed,
        map=binding(path),
        fit_rows=len(x),
        objective=float(pf.objective(mapping, x, y, seed)),
    )


def score_coco(root, maps, vision, text, classification, output):
    """Score each fixed map and aggregate means and sample standard deviations."""
    from prh import pairfree as pf
    from worldrep.data import records as data

    x, y = feature_rows(vision, root), feature_rows(text, root)
    if len(x) != 40504 or len(y) != 40504:
        raise ValueError("Formal COCO validation requires 40504 ordered pairs")

    classification_features = {
        name: (
            feature_rows(row["vision"], root),
            feature_rows(row["text"], root),
            load_rows(row["labels"], root),
        )
        for name, row in classification.items()
    }
    if set(classification_features) != {"CIFAR-10", "CIFAR-100", "ImageNet-100"}:
        raise ValueError("Formal classification pools changed")
    runs = []
    for row in maps:
        mapping = pf.Map.load(data.checked_path(row["map"], root))
        metrics = pf.scores(mapping, x, y, row["solver_seed"], classification_features)
        result = dict(
            state="completed",
            solver_seed=row["solver_seed"],
            map=row["map"],
            metrics=metrics,
        )
        write_json(
            Path(output) / ("seed-" + str(row["solver_seed"]) + ".json"), result
        )
        runs.append(result)
    values = {
        key: _summary_stats([row["metrics"][key] for row in runs])
        for key in runs[0]["metrics"]
    }
    result = dict(state="completed", metrics=values, runs=runs)
    write_json(Path(output) / "summary.json", result)
    return result


def score_flickr(root, maps, vision, text, groups, output):
    import torch
    from prh import pairfree as pf
    from worldrep.data import records as data

    x, y = feature_rows(vision, root), feature_rows(text, root)
    runs = []
    for row in maps:
        mapping = pf.Map.load(data.checked_path(row["map"], root))
        scores = score(torch, mapping, x, y, groups)
        result = dict(
            state="completed",
            solver_seed=row["solver_seed"],
            map=row["map"],
            scores=scores,
        )
        write_json(
            Path(output) / ("seed-" + str(row["solver_seed"]) + ".json"), result
        )
        runs.append(result)
    metrics = {
        group: {
            key: _summary_stats([row["scores"][group][key] for row in runs])
            for key in ("foscttm", "r1")
        }
        for group in groups
    }
    result = dict(state="completed", metrics=metrics, runs=runs)
    write_json(Path(output) / "summary.json", result)
    return result


def score_wit(vision_layers, text_layers, neighbors=10):
    from prh import metrics
    import math

    result = {}
    for metric in ("mknn", "cka"):
        best, image_layer, text_layer = metrics.prh_score(
            vision_layers, text_layers, k=neighbors, metric=metric
        )
        last, _, _ = metrics.prh_score(
            vision_layers[-1:], text_layers[-1:], k=neighbors, metric=metric
        )
        if not math.isfinite(best) or not math.isfinite(last) or last > best + 1e-6:
            raise ValueError("Invalid layer-pair score")
        result[metric] = dict(
            best=best,
            last=last,
            best_layers=[image_layer, text_layer],
            last_layers=[len(vision_layers) - 1, len(text_layers) - 1],
        )
    return result


def evaluate_coco(root, recipe, inputs, output, device, pf):
    """Prepare optional text features and score the fixed COCO mappings."""
    from worldrep.experiments.external.features import coco_text_inputs

    inputs = coco_text_inputs(root, recipe, inputs, output, device, pf)
    return score_coco(
        root,
        inputs["maps"],
        inputs["vision"],
        inputs["text"],
        inputs["classification"],
        output,
    )


def evaluate_flickr(root, recipe, inputs, output, device):
    """Prepare optional text features and score the fixed FLICKR mappings."""
    from worldrep.data.records import read_bound
    from worldrep.experiments.external.features import flickr_text_inputs

    inputs = flickr_text_inputs(root, recipe, inputs, output, device)
    groups = inputs["groups"]
    if isinstance(groups, (str, Path)) or (
        isinstance(groups, dict) and "path" in groups and "full" not in groups
    ):
        loaded = read_bound(groups, root)
        groups = (
            loaded["flickr-test"]["groups"]
            if isinstance(loaded, dict) and "flickr-test" in loaded
            else loaded
        )
    return score_flickr(
        root,
        inputs["maps"],
        inputs["vision"],
        inputs["text"],
        groups,
        output,
    )


def fit_map_from_inputs(root, recipe, inputs, output):
    """Fit the configured mapping and save its measurement record."""
    result = fit_map(
        root,
        inputs["vision"],
        inputs["text"],
        recipe["seed"],
        output,
        workers=recipe.get("workers", 8),
        kind=recipe.get("mapping_kind", "unpaired"),
    )
    write_json(output.with_suffix(".json"), result)
    return result


def evaluate_wit(root, recipe, inputs, output, device):
    """Score WIT layer features and record their model protocol."""
    from worldrep.experiments.external.features import wit_layers
    from worldrep.models.encoders import QWEN_WIT_REVISION
    from worldrep.common.io import write_result

    vision, text, vision_binding, text_binding, qwen = wit_layers(
        root, recipe, inputs, output, device
    )
    result = score_wit(vision, text, recipe.get("neighbors", 10))
    result["features"] = dict(vision_layers=vision_binding, text_layers=text_binding)
    if qwen:
        result["text_protocol"] = dict(
            model="Qwen/Qwen3-8B",
            revision=QWEN_WIT_REVISION,
            pooling="per-layer mean over non-padding input tokens",
            max_length=512,
            inference_batch=recipe.get("inference_batch", 32),
            dtype="bfloat16",
        )
    write_result(output, result)
    return result


def published_references(root, inputs, output):
    """Load hash-bound published comparison records."""
    from worldrep.common.io import write_result

    from worldrep.data.records import read_bound

    if not isinstance(inputs["records"], dict) or not inputs["records"].get("sha256"):
        raise ValueError("Published references require a frozen file digest")
    records = read_bound(inputs["records"], root)
    result = dict(
        state="completed",
        provenance="published-reference",
        source=inputs["records"],
        records=records,
    )
    write_result(output, result)
    return result
