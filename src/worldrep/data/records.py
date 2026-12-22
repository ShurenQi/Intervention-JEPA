"""Bound inputs for text training and cross-modal evaluation."""

from collections import defaultdict
from pathlib import Path
import hashlib
import json
import csv
import re
from worldrep.common.io import sha256

COLOR = re.compile(r"\b(?:red|blue)\b", re.IGNORECASE)


def checked_path(value, root=None):
    path = Path(value["path"] if isinstance(value, dict) else value)
    if not path.is_absolute():
        path = Path(root or ".") / path
    path = Path(path).resolve(strict=True)
    if (
        isinstance(value, dict)
        and value.get("sha256")
        and sha256(path) != value["sha256"]
    ):
        raise ValueError("Changed bound dataset/checkpoint: " + str(path))
    if "transfer" in path.parts:
        raise ValueError("Runtime input cannot live in transfer")
    return path


def read_bound(value, root=None):
    if isinstance(value, dict) and "path" not in value:
        return value
    if isinstance(value, list):
        return value
    return json.loads(checked_path(value, root).read_text(encoding="utf-8-sig"))


def coco_groups(annotation, root=None):
    """Read COCO captions in annotation order, grouped by sorted image identity."""
    annotation = read_bound(annotation, root)
    captions = defaultdict(list)
    for row in annotation["annotations"]:
        captions[int(row["image_id"])].append(row["caption"])
    images = sorted(annotation["images"], key=lambda row: int(row["id"]))
    return dict(
        photo_ids=[int(row["id"]) for row in images],
        references=[captions[int(row["id"])] for row in images],
        file_names=[row["file_name"] for row in images],
    )


def flickr_captions(
    annotation, root=None, *, split="train", photo_ids=None, exclude_ids=()
):
    """Read five captions per image in Karpathy CSV order."""
    with checked_path(annotation, root).open(encoding="utf-8", newline="") as stream:
        raw = [row for row in csv.DictReader(stream) if row["split"] == split]
    keys = [int(Path(row["filename"]).stem) for row in raw]
    captions = [json.loads(row["raw"]) for row in raw]
    if (
        len(set(keys)) != len(keys)
        or set(keys) & set(exclude_ids)
        or any(
            len(group) != 5 or any(not text.strip() for text in group)
            for group in captions
        )
    ):
        raise ValueError("Invalid disjoint Flickr caption split")
    lookup = dict(zip(keys, captions, strict=True))
    selected = keys if photo_ids is None else photo_ids
    return dict(photo_ids=selected, references=[lookup[key] for key in selected])


def rows(value, root=None):
    value = read_bound(value, root)
    return value["rows"] if isinstance(value, dict) else value


def load_manifest(value, root=None):
    value = read_bound(value, root)
    actual = hashlib.sha256(
        json.dumps(
            {k: v for k, v in value.items() if k != "identity"},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    if actual != value.get("identity"):
        raise ValueError("Changed intervention data manifest")
    for part in ("update", "calibration", "holdout"):
        chosen = [r for r in value["text"] if r["partition"] == part]
        if not chosen or len({r["image_id"] for r in chosen}) != len(chosen):
            raise ValueError("Invalid text partition: " + part)
    return value


def natural_records(root, manifest):
    annotation = read_bound(manifest["binding"]["assets"]["captions_train2014"], root)
    excluded = {r["image_id"] for r in manifest["text"] if r["partition"] != "update"}
    ids = [i for i in manifest["pool_ids"]["text"] if i not in excluded]
    captions = defaultdict(list)
    retained = set(ids)
    for row in annotation["annotations"]:
        if row["image_id"] in retained:
            captions[row["image_id"]].append(row["caption"])
    if set(captions) != retained:
        raise ValueError("Missing natural replay captions")
    return [dict(image_id=i, captions=captions[i]) for i in ids]


def training_records(root, spec):
    plan = (
        load_training_plan(spec["data_plan"], root)
        if spec["protocol"] == "redblue109"
        else None
    )
    manifest = load_manifest(spec.get("manifest") or plan["manifest"], root)
    partitions = {
        p: [r for r in manifest["text"] if r["partition"] == p]
        for p in ("update", "calibration", "holdout")
    }
    natural = natural_records(root, manifest)
    if spec["protocol"] == "redblue33":
        update = partitions["update"]
        if spec.get("coverage_source"):
            pool = read_bound(spec["coverage_source"], root)
            lookup = {r["image_id"]: r for r in pool["rows"]}
            wanted = pool["coverage"][str(spec["coverage"])]
            if len(wanted) != spec["coverage"] or len(set(wanted)) != len(wanted):
                raise ValueError("Invalid coverage budget")
            update = [lookup[i] for i in wanted]
            if {r["image_id"] for r in update} & {
                r["image_id"] for p in ("calibration", "holdout") for r in partitions[p]
            }:
                raise ValueError("Coverage overlaps fixed evaluation folds")
        return dict(
            base=partitions["update"],
            update=update,
            calibration=partitions["calibration"],
            internal=partitions["holdout"],
            natural=natural,
        )
    coverage = str(spec["coverage"])
    support = (
        "cal58"
        if spec["r_support"] == "cal58"
        else "update" + coverage + "_plus_cal_dedup"
    )
    allowed = set(read_bound(plan["natural"], root)["image_ids"])
    return dict(
        base=rows(plan["coverage"]["198"], root),
        update=rows(plan["coverage"][coverage], root),
        calibration=rows(plan["R_support"][support], root),
        internal=rows(plan["internal64"], root),
        natural=[r for r in natural if r["image_id"] in allowed],
    )


def load_training_plan(value, root=None):
    """Load scale-specific scene pools and verify their content identities."""
    data = read_bound(value, root)
    actual = hashlib.sha256(
        json.dumps(
            {k: v for k, v in data.items() if k != "identity"},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    if data.get("identity") != actual:
        raise ValueError("Changed 109M training data plan")
    runtime = data.get("full_runtime_checks", {})
    if (
        data.get("state") != "prepared"
        or not all(
            runtime.get(k) is True
            for k in ("completed", "captions_completed", "tokens_completed")
        )
        or not all(
            data.get("audits", {}).get(k, {}).get("completed") is True
            for k in ("captions", "tokens")
        )
    ):
        raise ValueError("The full caption/token checks have not passed")
    if "coverages" in data:

        data = dict(
            data,
            coverage={k: v["records"] for k, v in data["coverages"].items()},
            calibration=data["calibration_records58"],
            holdout=data["holdout_records58"],
            internal64=data["internal_records64"],
            natural=dict(image_ids=data["natural_ids"]),
            natural_excluded_image_ids=data["natural_exclusion_ids"],
            R_support={
                "cal58": data["relation_support"]["cal58"]["records"],
                "update198_plus_cal_dedup": data["relation_support"]["update198+cal"][
                    "records"
                ],
                "update396_plus_cal_dedup": data["relation_support"]["update396+cal"][
                    "records"
                ],
            },
        )
    for key in (
        "manifest",
        "coverage",
        "calibration",
        "holdout",
        "internal64",
        "natural",
        "R_support",
    ):
        if key not in data:
            raise ValueError("Training data plan lacks " + key)
    checked_path(data["manifest"], root)
    for key, count in (("calibration", 58), ("holdout", 58), ("internal64", 64)):
        if len(rows(data[key], root)) != count:
            raise ValueError("Incorrect " + key + " roster")
    for coverage in ("198", "396"):
        if len(rows(data["coverage"][coverage], root)) != int(coverage):
            raise ValueError("Incorrect coverage roster")
    natural = read_bound(data["natural"], root)["image_ids"]
    if len(natural) != 41267 or len(set(natural)) != 41267:
        raise ValueError("Require 41,267 distinct natural worlds")
    internal = {int(r["image_id"]) for r in rows(data["internal64"], root)}
    forbidden = {int(v) for v in data.get("forbidden_external_ids", [])}
    excluded = {int(v) for v in data.get("natural_excluded_image_ids", [])}
    if not internal <= excluded or (internal | forbidden) & set(natural):
        raise ValueError("Diagnostic worlds leak into natural replay")
    for pool in [
        data["calibration"],
        *data["coverage"].values(),
        *data["R_support"].values(),
    ]:
        if (internal | forbidden) & {int(r["image_id"]) for r in rows(pool, root)}:
            raise ValueError("Diagnostic worlds leak into intervention training")
    return data


def known_overlaps(annotation, test_ids, photo_url):
    rows = json.loads(annotation.read_bytes())["images"]
    if len(rows) != 82783 or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Expected the official COCO train2014 image roster")
    shared = set()
    for row in rows:
        match = photo_url.search(row.get("flickr_url") or "")
        if match and int(match[1]) in test_ids:
            shared.add(int(match[1]))
    return shared


def evaluation_groups(photo_ids, captions, shared, categories):

    trained = {alias for names in categories.values() for alias in names}
    expression = (
        r"\b(?:"
        + "|".join(re.escape(alias) for alias in sorted(trained))
        + r")(?:s|es)?\b"
    )
    category = re.compile(expression, re.IGNORECASE)
    clean = [i for i, photo in enumerate(photo_ids) if photo not in shared]
    return {
        "full": list(range(len(photo_ids))),
        "without_known_coco_train_overlap": clean,
        "without_red_or_blue_mentions": [
            i for i in clean if not any(COLOR.search(c) for c in captions[i])
        ],
        "without_trained_category_mentions": [
            i for i in clean if not any(category.search(c) for c in captions[i])
        ],
    }
