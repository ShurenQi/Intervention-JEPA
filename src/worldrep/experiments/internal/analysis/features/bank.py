"""Collect and measure paired features from frozen representations."""

from worldrep.common.paths import data_root
from worldrep.common.io import identity
from worldrep.common.io import write_json

from worldrep.common.io import sha256
from worldrep.common.paths import CONFIG_ROOT
from datetime import datetime, timezone
import copy
import hashlib
import json
import os
from pathlib import Path, PurePosixPath

import numpy as np


FORMAT = "world-explanation-visuals-v1"
NAMES = ("ROT", "MIRROR", "BRIGHTNESS", "CONTRAST")


def configuration(config=None):
    value = json.loads((CONFIG_ROOT / "analysis.json").read_text("utf-8"))
    if config is not None:
        value.update(copy.deepcopy(config))
    if value.get("format") != FORMAT or value.get("primitive_names") != list(NAMES):
        raise ValueError(
            "Require the four fixed rotation/mirror/photometric primitives"
        )
    if value.get("bases") != ["joint"] or not isinstance(value.get("output"), str):
        raise ValueError(
            "Require the completed joint representation in its feature output"
        )
    for key in (
        "seed",
        "train_originals",
        "dev_originals",
        "map_originals",
        "batch_size",
        "components",
    ):
        if (
            isinstance(value[key], bool)
            or not isinstance(value[key], int)
            or value[key] < (0 if key == "seed" else 1)
        ):
            raise ValueError("Invalid visualization integer: " + key)
    if value["dev_originals"] < 2 or value["map_originals"] > value["dev_originals"]:
        raise ValueError("Need paired DEV originals and a nested fixed display cohort")
    lo, hi = value["display_percentiles"]
    if not 0 <= lo < hi <= 100:
        raise ValueError("Invalid fixed TRAIN display percentiles")
    return value


def selected_records(records, split, count, seed):
    """Select original images by deterministic ID hashes."""
    rows = [r for r in records if r["split"] == split]
    if count > len(rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Insufficient or repeated indexed originals")
    rows.sort(
        key=lambda r: hashlib.sha256((str(seed) + ":" + r["id"]).encode()).hexdigest()
    )
    return rows[:count]


def read_indexed_rgb(indexed, record):
    """Read the indexed full-resolution RGB image."""
    from PIL import Image
    from worldrep.data.controlled.images import pixel_sha

    if (
        record["split"] not in ("train", "dev")
        or indexed.by_id.get(record["id"]) != record
    ):
        raise ValueError("Only unchanged indexed TRAIN/DEV records are enabled")
    logical = PurePosixPath(record["image"])
    if logical.is_absolute() or ".." in logical.parts or logical.parts[0] != "data":
        raise ValueError("Unsafe logical original path")
    path = indexed.root.joinpath(*logical.parts[1:])
    if not path.resolve().is_relative_to(indexed.root):
        raise ValueError("Original escaped the dataset root")
    with Image.open(path) as opened:
        image = opened.convert("RGB")
        image.load()
    if pixel_sha(image) != record["content_sha256"]:
        raise ValueError("Uncovered locked RGB mismatch: " + record["id"])
    return image


def controlled_start(indexed, record, cfg):
    """Construct the epoch-zero state for an indexed original."""
    import torch
    import torch.nn.functional as F
    from worldrep.data.controlled.dataset import build_protocol
    from worldrep.data.controlled.protocol import State
    from worldrep.data.controlled.protocol import srgb_to_linear
    from worldrep.data.controlled.protocol import sample_actions

    rng = torch.Generator().manual_seed(
        int(
            hashlib.sha256(
                (str(cfg["seed"]) + ":" + record["id"] + ":0").encode()
            ).hexdigest()[:16],
            16,
        )
        % (2**63 - 1)
    )
    image = torch.from_numpy(
        np.array(read_indexed_rgb(indexed, record), copy=True)
    ).permute(2, 0, 1)
    image = srgb_to_linear(image.float().unsqueeze(0) / 255)
    if min(image.shape[-2:]) < 3:
        raise ValueError("Original too small: " + record["id"])
    if torch.rand((), generator=rng) < cfg["data"]["shared_blur_probability"]:
        image = F.avg_pool2d(F.pad(image, (1, 1, 1, 1), mode="reflect"), 3, 1)
    protocol = build_protocol(cfg)
    lo, hi = cfg["data"]["view_extent"]
    extent = lo + float(torch.rand((), generator=rng)) * (hi - lo)
    margin = 1 - extent * (1.0 + protocol.action_radius) - 1 / min(image.shape[-2:])
    if margin <= 0:
        raise ValueError("Original does not cover the unchanged world geometry")
    center = (torch.rand(2, generator=rng) * 2 - 1) * margin
    state = State.initial(center[None], torch.eye(2)[None] * extent)

    sample_actions(1, protocol, state.c, generator=rng)
    torch.randint(4, (), generator=rng)
    boxes = torch.tensor(record["boxes"] or [[0.0, 0.0, 0.0, 0.0]]).reshape(1, -1, 4)
    return image, state, boxes, protocol


def fit_pca(values, count=16, split="train"):
    """Fit covariance PCA on training features without whitening."""
    if split != "train":
        raise ValueError("PCA fitting on DEV/TEST is forbidden")
    x = np.asarray(values, dtype=np.float64).reshape(-1, values.shape[-1])
    if len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("PCA needs finite TRAIN feature vectors")
    mean = x.mean(0)
    centered = x - mean
    eigenvalues, vectors = np.linalg.eigh(centered.T @ centered / len(x))
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues, vectors = np.maximum(eigenvalues[order], 0), vectors[:, order].T

    pivots = np.argmax(np.abs(vectors), axis=1)
    signs = np.sign(vectors[np.arange(len(vectors)), pivots])
    vectors *= np.where(signs == 0, 1, signs)[:, None]
    if eigenvalues.sum() <= 1e-15:
        raise ValueError("Cannot visualize a constant feature bank with PCA")
    k = min(count, len(vectors))
    return dict(
        mean=mean.astype(np.float32),
        components=vectors[:k].astype(np.float32),
        eigenvalues=eigenvalues.astype(np.float64),
        fitted_split="train",
        fitted_vectors=len(x),
    )


def project(values, pca):
    return (np.asarray(values) - pca["mean"]) @ pca["components"].T


def fixed_color_range(train_values, pca, percentiles):
    coords = project(train_values, pca)[..., :3].reshape(-1, 3)
    limits = np.percentile(coords, percentiles, axis=0)
    limits[1] = np.maximum(limits[1], limits[0] + 1e-8)
    return limits.astype(np.float32)


def covariance_spectrum(values):
    x = np.asarray(values, dtype=np.float64).reshape(-1, values.shape[-1])
    x = x - x.mean(0)
    eig = np.maximum(np.linalg.eigvalsh(x.T @ x / max(1, len(x)))[::-1], 0)
    total = float(eig.sum())
    if total <= 1e-20:
        return eig, 0.0
    probability = eig / total
    positive = probability > 0
    rank = float(np.exp(-(probability[positive] * np.log(probability[positive])).sum()))
    return eig, rank


def paired_statistics(coordinate, predicted, target, valid, train_scale):
    """Compute one paired measurement per independent original."""
    valid = np.asarray(valid, dtype=bool)
    if (
        coordinate.shape != predicted.shape
        or target.shape != predicted.shape
        or valid.shape != target.shape[:2]
    ):
        raise ValueError("Unmatched feature or visibility banks")
    if len(target) < 2 or not valid.any(1).all() or train_scale <= 0:
        raise ValueError(
            "Need matched originals, common support and positive TRAIN scale"
        )

    valid = valid & np.roll(valid, 1, axis=0)
    if not valid.any(1).all():
        raise ValueError("Shuffled-original comparison has no common visible support")

    def distances(x, y):
        e = np.square(np.asarray(x, np.float64) - y).sum(-1)
        return np.sqrt((e * valid).sum(1) / valid.sum(1)) / train_scale

    actual_change = target - coordinate
    predicted_change = predicted - coordinate
    numerator = (actual_change * predicted_change).sum(-1)
    denominator = np.linalg.norm(actual_change, axis=-1) * np.linalg.norm(
        predicted_change, axis=-1
    )
    informative = valid & (denominator > 1e-10)
    cosine = np.divide(
        numerator, denominator, out=np.zeros_like(numerator), where=informative
    )
    return dict(
        coordinate_to_target=distances(coordinate, target),
        prediction_to_target=distances(predicted, target),
        shuffled_prediction_to_target=distances(np.roll(predicted, 1, axis=0), target),
        actual_change_norm=distances(target, coordinate),
        predicted_change_norm=distances(predicted, coordinate),
        change_cosine_per_original=(cosine * informative).sum(1)
        / np.maximum(1, informative.sum(1)),
        informative_change_patches=informative.sum(1),
    )


def readout_basis(weight):
    """Extract the saved affine RGB and occupancy directions."""
    w = np.asarray(weight, np.float64)
    _, s, vh = np.linalg.svd(w, full_matrices=False)
    rank = int((s > max(w.shape) * np.finfo(float).eps * max(float(s[0]), 1e-30)).sum())
    return vh[:rank].astype(np.float32)


def extract_features(
    model, indexed, records, scientific, relations, device, batch_size, progress, split
):
    import torch
    from worldrep.data.controlled.protocol import RigidPrimitive as P
    from worldrep.data.controlled.protocol import correspondence
    from worldrep.data.controlled.protocol import render
    from worldrep.data.controlled.protocol import warp

    arrays = {
        k: []
        for k in (
            "source",
            "coordinate",
            "predicted",
            "target",
            "valid",
            "source_rgb",
            "target_rgb",
        )
    }
    for start in range(0, len(records), batch_size):
        rows = records[start : start + batch_size]
        sources, targets, maps = [], [[] for _ in NAMES], [[] for _ in NAMES]
        for record in rows:
            image, state, boxes, protocol = controlled_start(
                indexed, record, scientific
            )
            sources.append(render(image, state, protocol, boxes)[0])
            for g in P:
                endpoint = state.intervene(g, protocol)
                targets[int(g)].append(render(image, endpoint, protocol, boxes)[0])
                maps[int(g)].append(correspondence(state, endpoint, protocol.patch_hw))
        source_images = torch.cat(sources)
        source = model(source_images.to(device)).float()
        coordinates, predictions, endpoints, masks = [], [], [], []
        for g in P:
            from worldrep.data.controlled.protocol import SamplingMap

            mapping = SamplingMap(
                torch.cat([m.grid for m in maps[int(g)]]),
                torch.cat([m.valid for m in maps[int(g)]]),
            )
            coordinate = warp(source, mapping.to(device), model.patch_hw)
            coordinates.append(coordinate.cpu())
            predictions.append((coordinate @ relations[int(g)].T).cpu())
            endpoints.append(model(torch.cat(targets[int(g)]).to(device)).float().cpu())
            masks.append(mapping.valid)
        arrays["source"].append(source.cpu().numpy())
        for key, values in (
            ("coordinate", coordinates),
            ("predicted", predictions),
            ("target", endpoints),
            ("valid", masks),
        ):
            arrays[key].append(torch.stack(values, 1).numpy())
        arrays["source_rgb"].append(display_rgb(source_images))
        arrays["target_rgb"].append(
            np.stack([display_rgb(torch.cat(t)) for t in targets], 1)
        )
        if progress:
            progress(
                dict(
                    phase=split + "_feature_encoding",
                    originals=start + len(rows),
                    total_originals=len(records),
                )
            )
    return {key: np.concatenate(value) for key, value in arrays.items()}


def display_rgb(world):
    from worldrep.data.controlled.protocol import linear_to_srgb

    return (
        (
            linear_to_srgb(world * 0.25 + 0.5)
            .clamp(0, 1)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
            * 255
        )
        .round()
        .astype(np.uint8)
    )


def _animation(model, indexed, record, scientific, relations, device):
    import torch
    from worldrep.data.controlled.protocol import RigidPrimitive as P
    from worldrep.data.controlled.protocol import correspondence
    from worldrep.data.controlled.protocol import render
    from worldrep.data.controlled.protocol import warp

    image, initial, boxes, protocol = controlled_start(indexed, record, scientific)
    observation = render(image, initial, protocol, boxes)[0]
    U = model(observation.to(device)).float()
    states, current, R = [], initial, torch.eye(model.channels, device=device)
    for k in range(4):
        if k:
            current = current.intervene(P.ROT, protocol)
            R = relations[0] @ R
        actual_image = render(image, current, protocol, boxes)[0]
        mapping = correspondence(initial, current, protocol.patch_hw).to(device)
        coordinate = warp(U, mapping, model.patch_hw)
        states.append(
            dict(
                source=U.cpu().numpy()[0],
                coordinate=coordinate.cpu().numpy()[0],
                predicted=(coordinate @ R.T).cpu().numpy()[0],
                target=model(actual_image.to(device)).float().cpu().numpy()[0],
                valid=mapping.valid.cpu().numpy()[0],
                image=display_rgb(actual_image)[0],
            )
        )
    return {key: np.stack([s[key] for s in states]) for key in states[0]}


def collect(root, world, output, device, base, progress=None, config=None):
    """Collect frozen features for the selected representation."""
    import torch
    from PIL import features as pillow_features
    import PIL

    root, world = Path(root).resolve(), Path(world).resolve()
    os.environ["WORLDREP_WORKSPACE"] = str(root)
    from worldrep.experiments.internal.representation.inputs import load_base
    from worldrep.experiments.internal.representation.inputs import frozen_digest
    from worldrep.data.controlled.images import IndexedImages

    cfg = configuration(config)
    if base not in cfg["base_paths"]:
        raise ValueError("Unknown frozen base")
    destination = Path(output).resolve() / base
    input_roots = [
        (root / v).resolve().parent.parent for v in cfg["base_paths"].values()
    ]
    if any(
        destination == p
        or destination.is_relative_to(p)
        or p.is_relative_to(destination)
        for p in input_roots
    ):
        raise ValueError("Visualization output overlaps input model output")
    base_cfg = dict(
        base_paths={k: str(root / p) for k, p in cfg["base_paths"].items()},
        seed=0,
        data=dict(workers=0),
    )
    frozen = load_base(base_cfg, base, torch.device(device))
    indexed = IndexedImages(data_root())
    train = selected_records(
        indexed.records, "train", cfg["train_originals"], cfg["seed"]
    )
    dev = selected_records(indexed.records, "dev", cfg["dev_originals"], cfg["seed"])
    if {r["content_sha256"] for r in train} & {r["content_sha256"] for r in dev}:
        raise ValueError("TRAIN/DEV original content overlap")
    cohort = dict(
        selection="ID-SHA256 before model results; no score-based examples",
        train=[dict(id=r["id"], content_sha256=r["content_sha256"]) for r in train],
        dev=[dict(id=r["id"], content_sha256=r["content_sha256"]) for r in dev],
        displayed_ids=[r["id"] for r in dev[: cfg["map_originals"]]],
        animation_id=dev[0]["id"],
    )
    before = frozen_digest(frozen)
    settings = dict(
        config=cfg,
        base=frozen.identity,
        index_sha256=indexed.index_sha256,
        cohort=cohort,
        source_sha256=sha256(__file__),
    )
    run_identity = identity(settings)
    destination.mkdir(parents=True, exist_ok=True)
    existing = destination / "metadata.json"
    if existing.is_file():
        stored_metadata = json.loads(existing.read_text("utf-8"))
        if stored_metadata.get("run_identity") != run_identity:
            raise ValueError(
                "Existing visualization has different inputs/config/code; use a distinct output"
            )
        if (
            stored_metadata.get("state") == "completed"
            and sha256(destination / "features.npz")
            == stored_metadata["features_sha256"]
        ):
            return stored_metadata
    write_json(destination / "cohort.json", cohort)
    metadata = dict(
        format=FORMAT,
        state="collecting",
        base=base,
        run_identity=run_identity,
        inputs=settings,
        carrier_layer=6,
        tensor_layout="original,primitive,patch,channel",
        cross_base_colors_comparable=False,
        projection="one fixed per-base TRAIN PCA; no whitening",
        color_scale="one TRAIN percentile range per PCA channel, shared by all maps and frames",
        animation="k=0,1,2,3 discrete ROT compositions; actual image rendered from original each time",
        pairing="same indexed original and target patch; shuffling rolls entire originals",
        statistical_unit="independent original; patch points are descriptive, not replicates",
        frozen_before=before,
        created_utc=datetime.now(timezone.utc).isoformat(),
    )
    metadata["environment"] = dict(
        torch=str(torch.__version__),
        numpy=np.__version__,
        Pillow=PIL.__version__,
        JPEG=pillow_features.version("jpg"),
        device=str(device),
        feature_dtype="float32",
        covariance_dtype="float64",
    )
    write_json(existing, metadata)
    model, relations = frozen.model, frozen.relations.float()
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        a = extract_features(
            model,
            indexed,
            train,
            frozen.cfg,
            relations,
            device,
            cfg["batch_size"],
            progress,
            "TRAIN",
        )
        b = extract_features(
            model,
            indexed,
            dev,
            frozen.cfg,
            relations,
            device,
            cfg["batch_size"],
            progress,
            "DEV",
        )
        animation = _animation(model, indexed, dev[0], frozen.cfg, relations, device)
    train_real = np.concatenate(
        [a["source"], *[a["target"][:, g] for g in range(4)]], axis=0
    )
    pca = fit_pca(train_real, max(3, cfg["components"]))
    limits = fixed_color_range(train_real, pca, cfg["display_percentiles"])
    train_scale = float(np.sqrt(pca["eigenvalues"].sum()))
    payload = dict(
        b,
        relations=relations.detach().cpu().numpy(),
        pca_mean=pca["mean"],
        pca_components=pca["components"],
        pca_eigenvalues=pca["eigenvalues"],
        color_limits=limits,
        patch_hw=np.array(model.patch_hw),
        train_scale=np.array(train_scale),
        **{"animation_" + k: v for k, v in animation.items()},
    )
    payload["source_pc_std"] = (
        project(a["source"], pca).reshape(-1, len(pca["components"])).std(0)
    )
    weight = frozen.head_state["readout.weight"].detach().cpu().numpy()
    payload["readout_weight"] = weight
    payload["readout_bias"] = frozen.head_state["readout.bias"].detach().cpu().numpy()
    basis = readout_basis(weight)
    payload["readout_basis"] = basis
    if cfg["include_readout_subspaces"]:
        for label, values in (
            ("row", train_real @ basis.T @ basis),
            ("kernel", train_real - train_real @ basis.T @ basis),
        ):
            sub = fit_pca(values, max(3, cfg["components"]))
            payload[label + "_pca_mean"] = sub["mean"]
            payload[label + "_pca_components"] = sub["components"]
    for g in range(4):
        delta = a["target"][:, g] - a["coordinate"][:, g]
        change = fit_pca(delta, 3)
        payload["change_mean_" + str(g)] = change["mean"]
        payload["change_components_" + str(g)] = change["components"]
    temporary = destination / ("features.tmp-" + str(os.getpid()) + ".npz")
    np.savez_compressed(temporary, **payload)
    os.replace(temporary, destination / "features.npz")
    after = frozen_digest(frozen)
    if after != before:
        raise RuntimeError("Frozen encoder/relation/head changed during visualization")
    metadata.update(
        state="completed",
        frozen_after=after,
        features_sha256=sha256(destination / "features.npz"),
        projection_fitted_vectors=pca["fitted_vectors"],
        train_scale=train_scale,
        q_head_rank=len(basis),
        originals=len(dev),
        patch_hw=list(model.patch_hw),
        completed_utc=datetime.now(timezone.utc).isoformat(),
    )
    write_json(existing, metadata)
    summarize(destination)
    return metadata


def load(directory):
    directory = Path(directory)
    meta = json.loads((directory / "metadata.json").read_text("utf-8"))
    if meta.get("format") != FORMAT or meta.get("state") != "completed":
        raise ValueError("Visualization collection is incomplete")
    if sha256(directory / "features.npz") != meta["features_sha256"]:
        raise ValueError("Collected feature identity changed")
    with np.load(directory / "features.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    return meta, arrays


def _directories(output):
    output = Path(output)
    return (
        [output]
        if (output / "metadata.json").is_file()
        else sorted(p.parent for p in output.glob("*/metadata.json"))
    )


def summarize(output):
    directories = _directories(output)
    if not directories:
        raise ValueError("No collected feature banks")
    results = {}
    for directory in directories:
        meta, data = load(directory)
        row = dict(
            state="completed",
            base=meta["base"],
            run_identity=meta["run_identity"],
            originals=len(data["source"]),
            comparison="within each frozen base; no common semantic color across bases",
            primitives={},
        )
        for g, name in enumerate(NAMES):
            stats = paired_statistics(
                data["coordinate"][:, g],
                data["predicted"][:, g],
                data["target"][:, g],
                data["valid"][:, g],
                float(data["train_scale"]),
            )
            spectra, ranks = {}, {}
            for k in ("coordinate", "predicted", "target"):
                spectra[k], ranks[k] = covariance_spectrum(
                    data[k][:, g][data["valid"][:, g]]
                )
            max_spectral_relative_difference = float(
                np.linalg.norm(spectra["coordinate"] - spectra["predicted"])
                / max(np.linalg.norm(spectra["coordinate"]), 1e-20)
            )
            row["primitives"][name] = dict(
                means={k: float(np.mean(v)) for k, v in stats.items()},
                effective_rank=ranks,
                orthogonal_spectrum_relative_difference=max_spectral_relative_difference,
                orthogonality_note="coordinate/prediction spectrum agreement is imposed by R orthogonality, not learning evidence",
                distances="per-original RMS channel-L2 / fixed TRAIN total standard deviation",
                pairing_note="endpoint alignment and shuffled-original distances test correspondence beyond cloud shape",
            )
        write_json(directory / "summary.json", row)
        results[meta["base"]] = row
    if len(directories) > 1 or Path(output) != directories[0]:
        write_json(
            Path(output) / "summary.json",
            dict(format=FORMAT, state="completed", bases=results),
        )
    return results if len(results) > 1 else next(iter(results.values()))
