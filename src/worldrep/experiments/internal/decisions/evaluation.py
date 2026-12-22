"""Counterfactual task decisions with matched frozen models."""

from worldrep.common.provenance import source_hashes as sources

from worldrep.common.io import identity as _json_digest
import hashlib
import json
import platform
from pathlib import Path

import torch
from PIL import Image
from PIL import features as pillow_features
import PIL

from worldrep.data.controlled.protocol import RigidPrimitive as P
from worldrep.common.io import sha256 as file_sha256
from worldrep.common.io import utc
from worldrep.common.io import write_json
from worldrep.experiments.internal.decisions.metrics import paired_interval
from worldrep.experiments.internal.decisions.metrics import select_indices
from worldrep.experiments.internal.decisions.metrics import tensor_digest
from worldrep.experiments.internal.decisions.planning import build_bank
from worldrep.experiments.internal.decisions.planning import candidate_actions
from worldrep.experiments.internal.decisions.planning import predict_outcomes
from worldrep.experiments.internal.decisions.planning import rgb_readout
from worldrep.experiments.internal.decisions.planning import score_decisions


def validate_originals(dataset, indices, progress):
    """Validate the indexed RGB images in the fixed development cohort."""
    from worldrep.common.paths import local_path

    rows = []
    for n, index in enumerate(indices, 1):
        record = dataset.records[index]
        if record.get("split") != "dev":
            raise ValueError("Only locked DEV originals may enter task decisions")
        path = local_path(record["image"])
        before = path.stat()
        with Image.open(path) as opened:
            image = opened.convert("RGB")
            image.load()
        digest = hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()
        if digest != record.get("content_sha256"):
            raise ValueError("DEV RGB differs from its locked index: " + record["id"])
        file_digest = file_sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError("DEV original changed during audit")
        rows.append(
            dict(id=record["id"], file_sha256=file_digest, content_sha256=digest)
        )
        if n == 1 or n % 64 == 0 or n == len(indices):
            progress(
                dict(
                    phase="selected_DEV_image_audit",
                    originals=n,
                    total_originals=len(indices),
                    updated_utc=utc(),
                )
            )
    return rows


def mechanisms_digest(payload):
    return tensor_digest(
        list(("model." + k, v) for k, v in payload["model"].state_dict().items())
        + list(("Phi." + k, v) for k, v in payload["predictor"].state_dict().items())
        + [("R", payload["relations"]), ("q_RGB", payload["readout"])]
    )


def runtime_identity(device):
    return dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        Pillow=PIL.__version__,
        JPEG=pillow_features.version("jpg"),
        cuda=torch.version.cuda,
        device_type=device.type,
        gpu_model=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32),
        cudnn_tf32=bool(torch.backends.cudnn.allow_tf32),
    )


def interval(values, seed=701):
    if len(values) < 2:
        return None
    return paired_interval(values, seed=seed, repetitions=1000)


def aggregate(rows):
    if not rows:
        raise ValueError("No completed independent-original decisions")
    names = list(rows[0]["methods"])
    output = {}
    for name in names:
        values = {
            metric: [
                v
                for row in rows
                for v in row["methods"][name]["per_original_" + metric]
            ]
            for metric in ("risk", "regret", "success")
        }
        output[name] = {
            metric: dict(
                mean=float(torch.tensor(x, dtype=torch.float64).mean()),
                CI95=interval(x),
                per_original=x,
            )
            for metric, x in values.items()
        }
    comparisons = {}
    for left, right in (
        ("coordinate_lhs", "connection_lhs"),
        ("coordinate_rhs", "connection_rhs"),
        ("initial_Phi_lhs", "connection_lhs"),
        ("initial_Phi_rhs", "connection_rhs"),
        ("uniform_random_action", "connection_lhs"),
        ("uniform_random_action", "connection_rhs"),
        ("uniform_random_action", "actual_endpoint_readout"),
        ("always_zero_action", "connection_lhs"),
        ("always_zero_action", "connection_rhs"),
    ):
        if left not in output or right not in output:
            continue
        differences = torch.tensor(
            output[left]["regret"]["per_original"], dtype=torch.float64
        ) - torch.tensor(output[right]["regret"]["per_original"], dtype=torch.float64)
        comparisons[left + "_minus_" + right] = interval(differences)
    agreement = [
        v for row in rows for v in (row["per_original_path_action_agreement"] or [])
    ]
    return dict(
        methods=output,
        paired_regret_reductions=comparisons,
        path_action_agreement=interval(agreement) if agreement else None,
        independent_originals=len(output[names[0]]["risk"]["per_original"]),
        goals_per_original=rows[0]["goals_per_original"],
        bootstrap_unit="original",
    )


def run(cfg, base, payload, output, device, progress):
    output, device = Path(output), torch.device(device)
    output.mkdir(parents=True, exist_ok=True)
    ds = payload["dataset"]
    if ds.split != "dev" or cfg["seed"] != ds.cfg["seed"]:
        raise ValueError("Frozen action inputs and task query seed/partition differ")
    for key in ("model", "predictor"):
        payload[key].eval().requires_grad_(False)
    frozen = mechanisms_digest(payload)
    count = int(cfg.get("dev_originals", 1024))
    indices = select_indices(ds, count, cfg["seed"] + 8401, balanced=True)
    inventory = validate_originals(ds, indices, progress)
    runtime = runtime_identity(device)
    identity = _json_digest(
        dict(
            config=cfg,
            inputs=payload["identity"],
            sources=sources(),
            runtime=runtime,
            selected_originals=inventory,
        )
    )
    identity_path = output / "identity.json"
    if (
        identity_path.exists()
        and json.loads(identity_path.read_text("utf-8")) != identity
    ):
        raise ValueError(
            "Existing task decisions use another model/config/code identity"
        )
    write_json(identity_path, identity)
    candidates = candidate_actions(
        ds.protocol.action_radius, cfg.get("candidate_fraction", 0.6)
    )
    zero_index = torch.where(candidates.eq(0).all(1))[0].item()
    batch_size = int(cfg.get("batch_size", 8))
    if batch_size < 1:
        raise ValueError("Positive microbatch required")
    report = dict(
        state="running",
        base=base,
        identity=identity,
        input_identity=payload["identity"],
        config=cfg,
        started_utc=utc(),
        frozen_before=frozen,
        queries={},
        runtime=runtime,
        selected_DEV_originals_sha256=_json_digest(inventory),
        task=dict(
            prediction="q_RGB(Phi_{a^g}(Gamma_g U)) and q_RGB(Gamma_g Phi_a U)",
            selection="argmin predicted goal loss over the same nine actions",
            scoring="actual chosen-action outcome loss minus actual optimal candidate loss",
            goals="each directly rendered candidate endpoint is used once as an observed goal",
            no_refitting=True,
            official_TEST_used=False,
            category_constancy_measured=False,
            independent_unit="original",
        ),
    )
    write_json(output / "checks.json", report)
    micro = int(cfg.get("encoder_batch_size", 16))
    if micro < 1:
        raise ValueError("Positive actual-endpoint encoder batch size required")
    for g in P:
        pieces, ids, digests = [], [], []
        for start in range(0, count, batch_size):
            part = output / "decisions" / g.name / ("originals-%06d.json" % start)
            selected = indices[start : start + batch_size]
            expected_ids = [ds.records[i]["id"] for i in selected]
            progress(
                dict(
                    phase="task_decisions",
                    query=g.name,
                    originals=start,
                    total_originals=count,
                    goals_per_original=len(candidates),
                    updated_utc=utc(),
                )
            )
            if part.exists():
                row = json.loads(part.read_text("utf-8"))
                if (
                    row.get("identity") != identity
                    or row.get("ids") != expected_ids
                    or row.get("query") != g.name
                ):
                    raise ValueError(
                        "Decision checkpoint original IDs or study identity differ"
                    )
                if row.get("row_sha256") != _json_digest(
                    {k: v for k, v in row.items() if k != "row_sha256"}
                ):
                    raise ValueError("Decision checkpoint content checksum differs")
            else:
                bank = build_bank(ds, selected, g, candidates)

                predicted = predict_outcomes(
                    payload["model"],
                    payload["predictor"],
                    payload["relations"],
                    payload["readout"],
                    bank["source"],
                    bank["actions"],
                    g,
                    ds.protocol,
                    device,
                )
                endpoint = bank["endpoints"].flatten(0, 1)
                reference = []
                with (
                    torch.no_grad(),
                    torch.autocast(device_type=device.type, enabled=False),
                ):
                    for offset in range(0, len(endpoint), micro):
                        value = payload["model"](
                            endpoint[offset : offset + micro].to(device)
                        )
                        reference.append(rgb_readout(value, payload["readout"]).cpu())
                predicted["actual_endpoint_readout"] = torch.cat(reference).reshape_as(
                    bank["truth"]
                )
                row = score_decisions(
                    predicted,
                    bank["truth"],
                    bank["valid"],
                    zero_index=zero_index,
                    tie_tolerance=float(cfg.get("tie_tolerance", 1e-12)),
                )
                row.update(
                    identity=identity,
                    ids=bank["ids"],
                    query=g.name,
                    original_digests=bank["original_digests"],
                    candidates=candidates.tolist(),
                    transported_actions=bank["transported_actions"].tolist(),
                    common_valid_patches=bank["valid"].sum(1).tolist(),
                    equal_public_geometry_support_for_all_candidates_and_paths=True,
                )
                row["true_optimal_risk_is_zero_for_candidate_goals"] = True
                row["risk_and_regret_are_identical_in_this_task"] = True
                row["row_sha256"] = _json_digest(row)
                write_json(part, row)
                del bank, predicted, endpoint, reference
            pieces.append(row)
            ids.extend(row["ids"])
            digests.extend(row["original_digests"])
        query = aggregate(pieces)
        query.update(
            ids=ids, physical_query_sha256=_json_digest(digests), intervention=g.name
        )
        reference = query["paired_regret_reductions"].get(
            "uniform_random_action_minus_actual_endpoint_readout"
        )
        query["actual_endpoint_readout_qualification"] = dict(
            lower_true_risk_than_uniform_random=bool(
                reference and reference["lower"] > 0
            ),
            paired_random_minus_endpoint_regret=reference,
            actual_endpoint_is_not_assumed_optimal=True,
        )
        write_json(output / ("query-" + g.name + ".json"), query)
        report["queries"][g.name] = dict(
            file="query-" + g.name + ".json",
            file_sha256=file_sha256(output / ("query-" + g.name + ".json")),
            physical_query_sha256=query["physical_query_sha256"],
            methods={
                name: {
                    metric: values[metric]["mean"]
                    for metric in ("risk", "regret", "success")
                }
                for name, values in query["methods"].items()
            },
            paired_regret_reductions=query["paired_regret_reductions"],
        )
        write_json(output / "checks.json", report)
    after = mechanisms_digest(payload)
    if after != frozen or any(
        p.grad is not None
        for key in ("model", "predictor")
        for p in payload[key].parameters()
    ):
        raise ValueError("Frozen phi/R/Phi/q changed during task decisions")
    report.update(
        state="completed",
        phase="done",
        completed_utc=utc(),
        frozen_after=after,
        frozen_bitwise_unchanged=True,
    )
    write_json(output / "checks.json", report)
    return report


def summarize(root, cfg):
    """Compare bases on matched originals with paired resampling."""
    root = Path(root)
    reports, queries = {}, {}
    for base in cfg["bases"]:
        reports[base] = json.loads((root / base / "checks.json").read_text("utf-8"))
        if reports[base].get("state") != "completed" or not reports[base].get(
            "frozen_bitwise_unchanged"
        ):
            raise ValueError("Complete every frozen task study before summarizing")
        queries[base] = {}
        for g in P:
            path = root / base / ("query-" + g.name + ".json")
            if reports[base]["queries"][g.name].get("file_sha256") != file_sha256(path):
                raise ValueError(
                    "Completed query content differs from its recorded checksum"
                )
            queries[base][g.name] = json.loads(path.read_text("utf-8"))
    result = dict(
        state="completed", config=cfg, queries={}, created_utc=utc(), PDF_updated=False
    )
    for g in P:
        rows = {b: queries[b][g.name] for b in cfg["bases"]}
        first = next(iter(rows.values()))
        if any(
            r["ids"] != first["ids"]
            or r["physical_query_sha256"] != first["physical_query_sha256"]
            for r in rows.values()
        ):
            raise ValueError("Task decisions are not paired across base models")
        result["queries"][g.name] = dict(
            bases={
                b: {k: v for k, v in r.items() if k != "methods"}
                | {
                    "methods": {
                        m: {
                            metric: {
                                k: v for k, v in values.items() if k != "per_original"
                            }
                            for metric, values in metrics.items()
                        }
                        for m, metrics in r["methods"].items()
                    }
                }
                for b, r in rows.items()
            }
        )
        result["queries"][g.name][
            "risk_equals_regret_for_observed_candidate_goals"
        ] = True
        if "joint" in rows and "zero" in rows:
            contributions = {}
            for path in ("lhs", "rhs"):

                def risk(base, method):
                    return torch.tensor(
                        rows[base]["methods"][method]["risk"]["per_original"],
                        dtype=torch.float64,
                    )

                r0c, rjc = risk("zero", "coordinate_" + path), risk(
                    "joint", "coordinate_" + path
                )
                r0r, rjr = risk("zero", "connection_" + path), risk(
                    "joint", "connection_" + path
                )
                contributions[path] = dict(
                    delta_repr=interval(r0c - rjc),
                    delta_op=interval(rjc - rjr),
                    delta_int=interval((rjc - rjr) - (r0c - r0r)),
                    total=interval(r0c - rjr),
                    definition="Risk of selected action in the real environment; each base keeps its own fixed Phi/q",
                )
            result["queries"][g.name]["contributions"] = contributions
        print(
            g.name,
            " | ".join(
                b
                + " success %.2f%% regret %.6g"
                % (
                    100 * rows[b]["methods"]["connection_lhs"]["success"]["mean"],
                    rows[b]["methods"]["connection_lhs"]["regret"]["mean"],
                )
                for b in cfg["bases"]
            ),
        )
    write_json(root / "summary.json", result)
    return result
