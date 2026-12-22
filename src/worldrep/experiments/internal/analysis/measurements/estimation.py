"""Estimate relation errors from finite sets of original images."""

from worldrep.common.paths import data_root
from worldrep.common.io import sha256
from worldrep.common.io import identity as record_identity
from worldrep.common.io import write_json
from contextlib import nullcontext
from datetime import datetime, timezone
import copy
import json
import os
from pathlib import Path
import time

import numpy as np

from worldrep.experiments.internal.analysis.features import bank

FORMAT = "world-explanation-estimation-v1"
NAMES = bank.NAMES


def configuration(config=None):
    value = bank.configuration()
    value.update(
        format=FORMAT,
        bases=["joint", "anchor", "zero"],
        output="explanation-estimation",
        train_originals=2048,
        dev_originals=64,
        budgets=[8, 16, 32, 64, 128, 256, 512, 1024],
        repeats=8,
        checkpoint_originals=128,
        subset_seed=462703,
    )
    if config:
        value.update(copy.deepcopy(config))
    if (
        value["format"] != FORMAT
        or value["bases"] != ["joint", "anchor", "zero"]
        or value["primitive_names"] != list(NAMES)
    ):
        raise ValueError(
            "Require the shared-estimator three-base, four-primitive study"
        )
    for key in (
        "train_originals",
        "dev_originals",
        "repeats",
        "batch_size",
        "checkpoint_originals",
    ):
        if (
            isinstance(value[key], bool)
            or not isinstance(value[key], int)
            or value[key] < 1
        ):
            raise ValueError("Invalid positive integer: " + key)
    for key in ("seed", "subset_seed"):
        if (
            isinstance(value[key], bool)
            or not isinstance(value[key], int)
            or value[key] < 0
        ):
            raise ValueError("Invalid seed: " + key)
    budgets = value["budgets"]
    if (
        not budgets
        or any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in budgets)
        or budgets != sorted(set(budgets))
        or budgets[-1] > value["train_originals"]
    ):
        raise ValueError(
            "Strictly increasing original budgets cannot exceed the fixed TRAIN pool"
        )
    if value["dev_originals"] < 2 or value["repeats"] < 2:
        raise ValueError("Need repeated subsets and at least two held-out originals")
    return value


def subset_buckets(originals, budgets, repeats, seed):
    """Construct nested subsets from one permutation per repeat."""
    if budgets[-1] > originals or budgets != sorted(set(budgets)):
        raise ValueError("Invalid nested original budgets")
    rng = np.random.default_rng(seed)
    ranks = np.empty((repeats, originals), np.int64)
    for repeat in range(repeats):
        order = rng.permutation(originals)
        ranks[repeat, order] = np.arange(1, originals + 1)
    return np.searchsorted(np.asarray(budgets), ranks, side="left")


def per_original_moments(
    coordinate, target, valid, device="cpu", include_covariance=True
):
    """Compute C_i = sum_p y_ip x_ip.T / visible_patches_i.

    Each original receives equal weight. Relations act on column vectors,
    so row-vector predictions use x @ R.T."""
    x, y = np.asarray(coordinate), np.asarray(target)
    valid = np.asarray(valid, bool)
    if (
        x.ndim != 4
        or x.shape != y.shape
        or valid.shape != x.shape[:-1]
        or x.shape[1] != 4
        or not valid.any(-1).all()
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Need matched finite [original, four, patch, channel] arrays")

    import torch

    torch_device = torch.device(device)
    tx = torch.as_tensor(x, dtype=torch.float64, device=torch_device)
    ty = torch.as_tensor(y, dtype=torch.float64, device=torch_device)
    mask = torch.as_tensor(valid, dtype=torch.float64, device=torch_device)
    count = mask.sum(-1)
    weighted_x = tx * mask[..., None]
    cross = torch.matmul(ty.transpose(-1, -2), weighted_x) / count[..., None, None]
    energy_x = (tx.square().sum(-1) * mask).sum(-1) / count
    energy_y = (ty.square().sum(-1) * mask).sum(-1) / count
    mean_y = (ty * mask[..., None]).sum(-2) / count[..., None]
    result = {
        "cross": cross.cpu().numpy(),
        "energy_x": energy_x.cpu().numpy(),
        "energy_y": energy_y.cpu().numpy(),
        "mean_y": mean_y.cpu().numpy(),
        "visible_patches": count.cpu().numpy(),
    }
    if include_covariance:
        covariance = (
            torch.matmul(tx.transpose(-1, -2), weighted_x) / count[..., None, None]
        )
        result["covariance"] = covariance.cpu().numpy()
    return result


def polar(cross):
    cross = np.asarray(cross, np.float64)
    if (
        cross.ndim != 2
        or cross.shape[0] != cross.shape[1]
        or not np.isfinite(cross).all()
    ):
        raise ValueError("Need one finite square cross moment")
    u, singular, vh = np.linalg.svd(cross, full_matrices=False)

    return u @ vh, singular


def risk(relation, stats):
    relation = np.asarray(relation, np.float64)
    value = float(
        stats["energy_x"] + stats["energy_y"] - 2 * np.sum(relation * stats["cross"])
    )
    roundoff = 1e-10 * max(1.0, float(stats["energy_x"] + stats["energy_y"]))
    if value < -roundoff:
        raise ArithmeticError("Negative squared endpoint error exceeds roundoff")
    return max(0.0, value)


def action_variability(relation, reference, source_covariance):
    """Measure held-out disagreement with the full-budget relation."""
    difference = np.asarray(relation, np.float64) - reference
    return max(0.0, float(np.sum((difference @ source_covariance) * difference)))


def write_npz(path, **values):
    path = Path(path)
    temporary = path.with_name(path.stem + ".tmp-" + str(os.getpid()) + ".npz")
    np.savez(temporary, **values)
    os.replace(temporary, path)


def save_checkpoint(directory, identity, count, buckets, energy_x, energy_y, timings):
    metadata_path = directory / "TRAIN-statistics.json"
    committed = (
        json.loads(metadata_path.read_text("utf-8")) if metadata_path.is_file() else {}
    )

    path = directory / ("TRAIN-statistics-%08d.npz" % count)
    write_npz(
        path,
        cross_buckets=buckets,
        energy_x=energy_x,
        energy_y=energy_y,
        processed=np.asarray(count, np.int64),
    )
    write_json(
        metadata_path,
        dict(
            run_identity=identity,
            processed=count,
            payload=path.name,
            sha256=sha256(path),
            timings=timings,
        ),
    )
    if committed.get("payload") and committed["payload"] != path.name:
        replaced_payload = directory / committed["payload"]
        if replaced_payload.parent == directory and replaced_payload.name.startswith(
            "TRAIN-statistics-"
        ):
            replaced_payload.unlink(missing_ok=True)


def load_checkpoint(directory, identity, shape):
    meta_path = directory / "TRAIN-statistics.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text("utf-8"))
    name = meta.get("payload", "")
    if not name.startswith("TRAIN-statistics-") or Path(name).name != name:
        raise ValueError("Invalid TRAIN sufficient-statistic checkpoint path")
    path = directory / name
    if meta["run_identity"] != identity or sha256(path) != meta["sha256"]:
        raise ValueError("Frozen TRAIN sufficient-statistic identity changed")
    with np.load(path, allow_pickle=False) as archive:
        values = {key: archive[key] for key in archive.files}
    if (
        values["cross_buckets"].shape != shape
        or values["energy_x"].shape != shape[:3]
        or values["energy_y"].shape != shape[:3]
        or int(values["processed"]) != meta["processed"]
        or not all(np.isfinite(v).all() for v in values.values())
    ):
        raise ValueError("Malformed sufficient-statistic checkpoint")
    return values["cross_buckets"], values["energy_x"], values["energy_y"], meta


def _scalar_stats(stats, g):
    return {key: values[g] for key, values in stats.items() if key != "visible_patches"}


def estimate_rows(buckets, energy_x, energy_y, dev, budgets, reference_originals=None):
    """Fit nested subsets and evaluate fixed held-out moments."""
    repeats, _, primitives, channels, _ = buckets.shape
    if (
        primitives != 4
        or energy_x.shape != buckets.shape[:3]
        or energy_y.shape != energy_x.shape
    ):
        raise ValueError("Unmatched original-normalized sufficient statistics")
    rows, spectra, relations = [], [], []
    total = buckets.sum(axis=1)
    reference_originals = reference_originals or budgets[-1]
    reference = [polar(total[0, g] / reference_originals)[0] for g in range(4)]
    for repeat in range(repeats):
        summed = np.zeros((4, channels, channels), np.float64)
        sx, sy = np.zeros(4), np.zeros(4)
        for b, n in enumerate(budgets):
            summed += buckets[repeat, b]
            sx += energy_x[repeat, b]
            sy += energy_y[repeat, b]
            for g, name in enumerate(NAMES):
                start = time.perf_counter()
                cross = summed[g] / n
                relation, singular = polar(cross)
                solve_seconds = time.perf_counter() - start
                heldout = _scalar_stats(dev, g)
                target_variance = float(
                    heldout["energy_y"] - np.square(heldout["mean_y"]).sum()
                )
                if target_variance <= 1e-12:
                    raise ValueError("Held-out endpoint feature variance is zero")
                error = risk(relation, heldout)
                reference_error = risk(reference[g], heldout)
                identity_error = risk(np.eye(channels), heldout)
                train_error = risk(
                    relation, dict(cross=cross, energy_x=sx[g] / n, energy_y=sy[g] / n)
                )

                closed_form = max(0.0, float((sx[g] + sy[g]) / n - 2 * singular.sum()))
                if not np.isclose(train_error, closed_form, atol=1e-7, rtol=1e-7):
                    raise ArithmeticError(
                        "Polar fit does not match its nuclear-norm minimum"
                    )
                excess_risk = max(0.0, float((error - reference_error) / target_variance))
                operator_error = float(
                    action_variability(
                        relation, reference[g], heldout["covariance"]
                    )
                    / max(heldout["energy_x"], 1e-20)
                )
                rows.append(
                    dict(
                        repeat=repeat,
                        originals=n,
                        primitive=name,
                        DEV_squared_error=error,
                        DEV_target_variance=target_variance,
                        DEV_normalized_error=error / target_variance,
                        reference_DEV_normalized_error=reference_error
                        / target_variance,
                        excess_risk=excess_risk,
                        operator_error=operator_error,
                        coordinate_DEV_normalized_error=identity_error
                        / target_variance,
                        TRAIN_squared_error=train_error,
                        finite_reference_action_variability=operator_error,
                        polar_solve_seconds=solve_seconds,
                        minimum_cross_singular_value=float(singular[-1]),
                        empirical_cross_rank=int(
                            np.sum(singular > singular[0] * 1e-10)
                        ),
                        orthogonality_residual=float(
                            np.linalg.norm(relation.T @ relation - np.eye(channels))
                            / np.sqrt(channels)
                        ),
                    )
                )
                spectra.append(singular)
                relations.append(relation.astype(np.float32))
    return rows, np.stack(spectra), np.stack(relations)


def select_cohort(indexed, cfg):
    train = bank.selected_records(
        indexed.records, "train", cfg["train_originals"], cfg["seed"]
    )
    dev = bank.selected_records(
        indexed.records, "dev", cfg["dev_originals"], cfg["seed"]
    )
    if set(r["id"] for r in train) & set(r["id"] for r in dev):
        raise ValueError("Independent TRAIN and DEV cohorts overlap")
    if set(r["content_sha256"] for r in train) & set(r["content_sha256"] for r in dev):
        raise ValueError("Independent TRAIN and DEV decoded originals overlap")
    if any(
        len({r["content_sha256"] for r in rows}) != len(rows) for rows in (train, dev)
    ):
        raise ValueError(
            "Repeated decoded content cannot count as independent originals"
        )
    public = {
        key: [{"id": r["id"], "content_sha256": r["content_sha256"]} for r in rows]
        for key, rows in (("train", train), ("dev", dev))
    }
    return train, dev, public


def collect(root, world, output, device, base, progress=None, config=None):
    import torch

    root, world, output = (
        Path(root).resolve(),
        Path(world).resolve(),
        Path(output).resolve(),
    )
    os.environ["WORLDREP_WORKSPACE"] = str(root)
    from worldrep.experiments.internal.representation.inputs import load_base
    from worldrep.experiments.internal.representation.inputs import frozen_digest
    from worldrep.data.controlled.images import IndexedImages

    cfg = configuration(config)
    if not output.is_relative_to(root / "outputs") or base not in cfg["bases"]:
        raise ValueError(
            "Use the independent canonical estimation output and a declared base"
        )
    directory = output / base
    directory.mkdir(parents=True, exist_ok=True)
    indexed = IndexedImages(data_root())
    train, dev_records, cohort = select_cohort(indexed, cfg)
    frozen = load_base(
        dict(
            base_paths={b: str(root / p) for b, p in cfg["base_paths"].items()},
            seed=0,
            data=dict(workers=0),
        ),
        base,
        torch.device(device),
    )
    before = frozen_digest(frozen)
    identity_inputs = dict(
        config=cfg,
        base=frozen.identity,
        cohort=cohort,
        frozen_digest=before,
        index_sha256=indexed.index_sha256,
        source_sha256=sha256(__file__),
        extractor_sha256=sha256(bank.__file__),
    )
    identity = record_identity(identity_inputs)
    committed = directory / "metadata.json"
    if committed.is_file():
        meta = json.loads(committed.read_text("utf-8"))
        if meta.get("run_identity") != identity:
            raise ValueError(
                "Estimation inputs changed; do not mix frozen cohorts or code"
            )
        if meta.get("state") == "completed":
            load(directory)
            return meta
    meta = dict(
        format=FORMAT,
        state="collecting",
        base=base,
        run_identity=identity,
        inputs=identity_inputs,
        frozen_before=before,
        created_utc=datetime.now(timezone.utc).isoformat(),
        statistical_unit="One independent original, equally weighted after averaging its visible patches",
        estimator="C_n = mean_i mean_visible_patch y x^T; R_n=polar(C_n), in O(d)",
        evaluation="Frozen DEV mean squared endpoint error / DEV endpoint feature variance",
        reference="Finite full-budget TRAIN fit; never a population or true relation",
        subset_band="Empirical variation across deterministic independent subset draws, not a DEV confidence interval",
        task_training=False,
        encoder_training=False,
    )
    write_json(committed, meta)
    write_json(directory / "cohort.json", cohort)
    model, checkpoint_relations = frozen.model, frozen.relations.float()
    model.eval().requires_grad_(False)
    channels = checkpoint_relations.shape[-1]
    bins = subset_buckets(
        len(train), cfg["budgets"], cfg["repeats"], cfg["subset_seed"]
    )

    shape = (cfg["repeats"], len(cfg["budgets"]) + 1, 4, channels, channels)
    restored = load_checkpoint(directory, identity, shape)
    if restored:
        buckets, ex, ey, cachemeta = restored
        processed, timings = cachemeta["processed"], cachemeta["timings"]
        if processed < 0 or processed > len(train):
            raise ValueError("TRAIN checkpoint count exceeds original cohort")
    else:
        buckets = np.zeros(shape, np.float64)
        ex, ey = np.zeros(shape[:3]), np.zeros(shape[:3])
        processed, timings = 0, dict(
            encoding_seconds=0.0,
            moment_seconds=0.0,
            aggregation_seconds=0.0,
            prefixes=[],
        )
    inference = (
        torch.inference_mode if hasattr(torch, "inference_mode") else nullcontext
    )
    with inference():
        last_checkpoint = processed
        start = processed
        while start < len(train):
            next_budget = next((n for n in cfg["budgets"] if n > start), len(train))
            end = min(start + cfg["batch_size"], next_budget)
            rows = train[start:end]
            tick = time.perf_counter()
            arrays = bank.extract_features(
                model,
                indexed,
                rows,
                frozen.cfg,
                checkpoint_relations,
                device,
                len(rows),
                None,
                "TRAIN",
            )
            timings["encoding_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            moments = per_original_moments(
                arrays["coordinate"],
                arrays["target"],
                arrays["valid"],
                device,
                include_covariance=False,
            )
            timings["moment_seconds"] += time.perf_counter() - tick
            tick = time.perf_counter()
            for repeat in range(cfg["repeats"]):
                indices = bins[repeat, start : start + len(rows)]
                np.add.at(buckets[repeat], indices, moments["cross"])
                np.add.at(ex[repeat], indices, moments["energy_x"])
                np.add.at(ey[repeat], indices, moments["energy_y"])
            timings["aggregation_seconds"] += time.perf_counter() - tick
            processed = start + len(rows)
            if processed in cfg["budgets"]:
                timings["prefixes"].append(
                    dict(
                        originals=processed,
                        **{
                            k: timings[k]
                            for k in (
                                "encoding_seconds",
                                "moment_seconds",
                                "aggregation_seconds",
                            )
                        },
                    )
                )
            if progress:
                progress(
                    dict(
                        phase="TRAIN_original_cross_statistics",
                        originals=processed,
                        total_originals=len(train),
                    )
                )
            if processed - last_checkpoint >= cfg[
                "checkpoint_originals"
            ] or processed == len(train):
                save_checkpoint(
                    directory, identity, processed, buckets, ex, ey, timings
                )
                last_checkpoint = processed
            del arrays, moments
            start = processed
        dev_meta = directory / "DEV-statistics.json"
        if dev_meta.is_file():
            cache = json.loads(dev_meta.read_text("utf-8"))
            if cache["run_identity"] != identity or cache["sha256"] != sha256(
                directory / "DEV-statistics.npz"
            ):
                raise ValueError("Fixed DEV sufficient statistics changed")
            with np.load(
                directory / "DEV-statistics.npz", allow_pickle=False
            ) as archive:
                dev = {key: archive[key] for key in archive.files}
        else:
            dev = {
                key: np.zeros(
                    (
                        (4, channels, channels)
                        if key in ("cross", "covariance")
                        else (4, channels) if key == "mean_y" else (4,)
                    ),
                    np.float64,
                )
                for key in ("cross", "covariance", "energy_x", "energy_y", "mean_y")
            }
            for start in range(0, len(dev_records), cfg["batch_size"]):
                rows = dev_records[start : start + cfg["batch_size"]]
                arrays = bank.extract_features(
                    model,
                    indexed,
                    rows,
                    frozen.cfg,
                    checkpoint_relations,
                    device,
                    len(rows),
                    None,
                    "DEV",
                )
                moments = per_original_moments(
                    arrays["coordinate"], arrays["target"], arrays["valid"], device
                )
                for key in dev:
                    dev[key] += moments[key].sum(0) / len(dev_records)
                if progress:
                    progress(
                        dict(
                            phase="DEV_fixed_cross_statistics",
                            originals=start + len(rows),
                            total_originals=len(dev_records),
                        )
                    )
            write_npz(directory / "DEV-statistics.npz", **dev)
            write_json(
                dev_meta,
                dict(
                    run_identity=identity,
                    sha256=sha256(directory / "DEV-statistics.npz"),
                ),
            )
    if progress:
        progress(
            dict(
                phase="nested_original_Procrustes_fits",
                fits=cfg["repeats"] * len(cfg["budgets"]) * 4,
            )
        )
    numeric, spectra, relations = estimate_rows(
        buckets, ex, ey, dev, cfg["budgets"], len(train)
    )
    write_npz(
        directory / "estimates.npz",
        relations=relations,
        cross_singular_values=spectra,
        subset_bucket_indices=bins,
        native_relations=checkpoint_relations.cpu().numpy(),
    )
    write_json(directory / "per-subset.json", numeric)
    write_json(
        directory / "cross-singular-values.json",
        dict(
            definition="Singular values of the empirical original-normalized cross moment",
            reference_pool_originals=len(train),
            rows=[
                dict(
                    repeat=row["repeat"],
                    originals=row["originals"],
                    primitive=row["primitive"],
                    singular_values=singular.tolist(),
                )
                for row, singular in zip(numeric, spectra)
            ],
        ),
    )
    after = frozen_digest(frozen)
    if before != after:
        raise RuntimeError(
            "Frozen encoder or source relations changed during estimation"
        )
    meta.update(
        state="completed",
        frozen_after=after,
        channels=channels,
        TRAIN_originals=len(train),
        DEV_originals=len(dev_records),
        timings=timings,
        allocated_cross_bucket_bytes=int(buckets.nbytes + ex.nbytes + ey.nbytes),
        completed_utc=datetime.now(timezone.utc).isoformat(),
        files={
            name: sha256(directory / name)
            for name in (
                json.loads((directory / "TRAIN-statistics.json").read_text("utf-8"))[
                    "payload"
                ],
                "TRAIN-statistics.json",
                "DEV-statistics.npz",
                "DEV-statistics.json",
                "estimates.npz",
                "per-subset.json",
                "cross-singular-values.json",
                "cohort.json",
            )
        },
    )
    write_json(committed, meta)
    summarize(directory)
    return meta


def load(directory):
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text("utf-8"))
    if (
        meta.get("format") != FORMAT
        or meta.get("state") != "completed"
        or meta.get("frozen_before") != meta.get("frozen_after")
        or record_identity(meta["inputs"]) != meta.get("run_identity")
    ):
        raise ValueError("Frozen estimation is incomplete or has changed identity")
    for name, digest in meta["files"].items():
        if sha256(directory / name) != digest:
            raise ValueError("Estimation artifact changed: " + name)
    rows = json.loads((directory / "per-subset.json").read_text("utf-8"))
    cfg = meta["inputs"]["config"]
    expected = {
        (r, n, g) for r in range(cfg["repeats"]) for n in cfg["budgets"] for g in NAMES
    }
    actual = {(row["repeat"], row["originals"], row["primitive"]) for row in rows}
    if actual != expected or len(rows) != len(expected):
        raise ValueError("Missing or duplicated independent-subset fits")
    return meta, rows


def summarize(output, cfg=None):
    output = Path(output)
    if not (output / "metadata.json").is_file():
        cfg = configuration(cfg)
        validate(output, cfg)
        result = dict(
            format=FORMAT,
            bases={base: summarize(output / base) for base in cfg["bases"]},
        )
        write_json(output / "summary.json", result)
        return result
    meta, rows = load(output)
    result = dict(
        format=FORMAT,
        base=meta["base"],
        run_identity=meta["run_identity"],
        normalized_error_definition="E_DEV mean_visible_patch ||U_g-R US_g||_2^2 / Var_DEV(U_g)",
        independent_originals=True,
        encoder_frozen=True,
        curves={},
        timings=meta["timings"],
    )
    for name in NAMES:
        result["curves"][name] = []
        for n in meta["inputs"]["config"]["budgets"]:
            subset = [
                row
                for row in rows
                if row["primitive"] == name and row["originals"] == n
            ]
            values = np.asarray([row["DEV_normalized_error"] for row in subset])
            excess = np.asarray(
                [
                    row.get(
                        "excess_risk",
                        max(
                            0.0,
                            row["DEV_normalized_error"]
                            - row.get("reference_DEV_normalized_error", 0.0),
                        ),
                    )
                    for row in subset
                ]
            )
            op_err = np.asarray(
                [
                    row.get(
                        "operator_error", row["finite_reference_action_variability"]
                    )
                    for row in subset
                ]
            )
            result["curves"][name].append(
                dict(
                    originals=n,
                    e_risk_mean=float(excess.mean()),
                    e_risk_p10_p90=np.quantile(excess, [0.1, 0.9]).tolist(),
                    e_op_mean=float(op_err.mean()),
                    e_op_p10_p90=np.quantile(op_err, [0.1, 0.9]).tolist(),
                    mean=float(values.mean()),
                    repeated_subset_p10_p90=np.quantile(values, [0.1, 0.9]).tolist(),
                    coordinate_error=float(
                        subset[0]["coordinate_DEV_normalized_error"]
                    ),
                    action_variability_mean=float(op_err.mean()),
                    polar_solve_seconds_median=float(
                        np.median([r["polar_solve_seconds"] for r in subset])
                    ),
                    repeats=len(subset),
                )
            )
    write_json(output / "summary.json", result)
    return result


def validate(output, cfg=None):
    cfg = configuration(cfg)
    shared = None
    for base in cfg["bases"]:
        meta, _ = load(Path(output) / base)
        if meta["base"] != base or meta["inputs"]["config"] != cfg:
            raise ValueError("Estimation base or configuration differs")
        current = {key: meta["inputs"][key] for key in ("cohort", "index_sha256")}
        if shared is not None and current != shared:
            raise ValueError("Estimation groups use different indexed originals")
        shared = current
    return shared
