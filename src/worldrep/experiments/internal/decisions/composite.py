"""Counterfactual task decisions under ordered intervention sequences."""

from worldrep.common.provenance import source_hashes as sources

from worldrep.common.paths import CONFIG_ROOT
import copy
import hashlib
import json
from pathlib import Path

import torch

from worldrep.data.controlled.protocol import RigidPrimitive as P
from worldrep.data.controlled.protocol import State
from worldrep.data.controlled.protocol import correspondence
from worldrep.data.controlled.protocol import render
from worldrep.data.controlled.protocol import transport_action
from worldrep.data.controlled.protocol import warp
from worldrep.data.controlled.actions import require_same_state
from worldrep.data.controlled.actions import render_world
from worldrep.models.dynamics import pure_warp
from worldrep.common.io import sha256 as file_sha256
from worldrep.common.io import utc
from worldrep.common.io import write_json
from worldrep.experiments.internal.decisions.metrics import select_indices
from worldrep.experiments.internal.decisions.planning import METHODS
from worldrep.experiments.internal.decisions.planning import candidate_actions
from worldrep.experiments.internal.decisions.planning import goal_costs
from worldrep.experiments.internal.decisions.planning import rgb_readout
from worldrep.experiments.internal.decisions.planning import score_decisions
from worldrep.experiments.internal.decisions.evaluation import aggregate
from worldrep.experiments.internal.decisions.evaluation import validate_originals
from worldrep.experiments.internal.decisions.evaluation import interval
from worldrep.experiments.internal.decisions.evaluation import mechanisms_digest
from worldrep.experiments.internal.decisions.evaluation import runtime_identity


WORLD = Path(__file__).resolve().parents[1]
DECLARED_QUERIES = (
    ("ROT_2", ("ROT", "ROT")),
    ("ROT_3", ("ROT", "ROT", "ROT")),
    ("ROT_MIRROR", ("ROT", "MIRROR")),
    ("MIRROR_ROT", ("MIRROR", "ROT")),
    ("BRIGHTNESS_CONTRAST", ("BRIGHTNESS", "CONTRAST")),
    ("CONTRAST_BRIGHTNESS", ("CONTRAST", "BRIGHTNESS")),
    ("ROT_BRIGHTNESS", ("ROT", "BRIGHTNESS")),
    ("MIRROR_CONTRAST", ("MIRROR", "CONTRAST")),
)
ORDER_CONTROL_QUERIES = (
    "ROT_MIRROR",
    "MIRROR_ROT",
    "BRIGHTNESS_CONTRAST",
    "CONTRAST_BRIGHTNESS",
)
ORDER_CONTROL = dict(
    methods=["wrong_order_lhs", "wrong_order_rhs"],
    queries=list(ORDER_CONTROL_QUERIES),
    replacement="reverse channel R order only; retain physical word, spatial maps and transported actions",
)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def word(value):
    if not isinstance(value, (tuple, list)) or not 2 <= len(value) <= 3:
        raise ValueError("Require a predeclared two- or three-primitive word")
    result = []
    for primitive in value:
        if isinstance(primitive, P):
            result.append(primitive)
        elif isinstance(primitive, str) and primitive in P.__members__:
            result.append(P[primitive])
        else:
            raise ValueError(
                "Composite queries use only ROT/MIRROR/BRIGHTNESS/CONTRAST"
            )
    return tuple(result)


def validate_config(cfg):
    declared = [
        (r.get("name"), tuple(r.get("word", ()))) for r in cfg.get("queries", ())
    ]
    if declared != list(DECLARED_QUERIES):
        raise ValueError(
            "Use the fixed, ordered composite queries declared before evaluation"
        )
    bases = cfg.get("bases", ())
    if (
        not bases
        or len(set(bases)) != len(bases)
        or set(bases) - {"joint", "anchor", "zero"}
        or cfg.get("seed") != 0
        or cfg.get("study") != "composite-counterfactual-use-v1"
        or cfg.get("output") != "composite-counterfactual-use"
    ):
        raise ValueError(
            "Require the declared seed0 frozen bases and dedicated composite output"
        )
    for key in ("dev_originals", "batch_size", "encoder_batch_size"):
        if (
            isinstance(cfg.get(key), bool)
            or not isinstance(cfg.get(key), int)
            or cfg[key] < (2 if key == "dev_originals" else 1)
        ):
            raise ValueError("Positive integer evaluation budgets required")
    if cfg.get("candidate_fraction") != 0.6 or cfg.get("tie_tolerance") != 1e-12:
        raise ValueError("Preserve the original nine-candidate grid and tie rule")
    inputs = cfg.get("inputs", {})
    if (
        inputs.get("completed_epoch") != 10
        or inputs.get("readout") != "balanced_TRAIN_q"
        or (
            "action_outputs" in inputs
            and (
                not set(bases).issubset(inputs["action_outputs"])
                or any(
                    not isinstance(path, str) or not path
                    for path in inputs["action_outputs"].values()
                )
            )
        )
    ):
        raise ValueError("Use the completed 10-pass Phi and its balanced TRAIN readout")
    if cfg.get("evaluation") != dict(
        bootstrap_repetitions=1000, confidence=0.95, bootstrap_unit="original"
    ):
        raise ValueError(
            "Bootstrap whole originals with the original 1000-replicate rule"
        )
    if cfg.get("save_predicted_candidate_costs") is not True:
        raise ValueError(
            "Retain internal candidate costs for the predeclared mechanism analysis"
        )
    if cfg.get("order_controls") != ORDER_CONTROL:
        raise ValueError(
            "Use the predeclared channel-order controls only on noncommuting pairs"
        )
    for row in cfg["queries"]:
        word(row["word"])
    return cfg


def read_config(path=None, *, action_outputs=None):
    value = (
        copy.deepcopy(path)
        if isinstance(path, dict)
        else json.loads(Path(path or CONFIG_ROOT / "composite.json").read_text("utf-8"))
    )
    if action_outputs is not None:
        value["inputs"]["action_outputs"] = copy.deepcopy(action_outputs)
    return validate_config(value)


def load_payload(base, root, device, cfg):
    validate_config(cfg)
    if base not in cfg["bases"]:
        raise ValueError("Base was not declared for this experiment")
    from worldrep.experiments.internal.decisions.inputs import load_completed

    return load_completed(base, root, device, cfg)


def states(source, sequence, protocol):
    result = [source]
    for g in word(sequence):
        result.append(result[-1].intervene(g, protocol))
    return result


def permuted_support(mask, g, hw):
    value = mask.reshape(-1, *hw)
    if g == P.ROT:
        value = torch.rot90(value, 1, (1, 2))
    elif g == P.MIRROR:
        value = value.flip(-1)
    return value.reshape_as(mask)


def public_geometry(actions, sequence, protocol):
    """Construct a common visible region for all execution paths."""
    sequence = word(sequence)
    if (
        actions.ndim != 3
        or actions.shape[-1] != 2
        or not actions.is_floating_point()
        or actions.requires_grad
        or not torch.isfinite(actions).all()
        or not actions.shape[0]
        or not actions.shape[1]
        or bool((actions.abs() > protocol.action_radius + 1e-7).any())
    ):
        raise ValueError("Require finite supported [original,candidate,2] actions")
    n, k, _ = actions.shape
    source = State.initial(
        actions.new_zeros(n, 2),
        torch.eye(2, device=actions.device, dtype=actions.dtype)[None].expand(n, 2, 2),
    )
    prefixes = states(source, sequence, protocol)
    maps = [
        correspondence(a, b, protocol.patch_hw) for a, b in zip(prefixes, prefixes[1:])
    ]
    if not all(bool(mapping.valid.all()) for mapping in maps):
        raise ValueError(
            "Declared rigid/photometric primitives must cover the entire lattice"
        )
    action_steps = [actions]
    for g in sequence:
        action_steps.append(
            transport_action(action_steps[-1].reshape(-1, 2), g, protocol).reshape(
                n, k, 2
            )
        )
    valid = []
    for i in range(k):
        a, transported = actions[:, i], action_steps[-1][:, i]
        acted_prefixes = states(source.act(a), sequence, protocol)
        target = prefixes[-1].act(transported)
        require_same_state(target, acted_prefixes[-1])
        direct = correspondence(
            source,
            target,
            protocol.patch_hw,
            path=tuple(prefixes[1:] + acted_prefixes[:-1]),
        )
        lhs = correspondence(prefixes[-1], target, protocol.patch_hw).valid
        rhs = correspondence(source, source.act(a), protocol.patch_hw).valid
        for g, before, after in zip(sequence, acted_prefixes, acted_prefixes[1:]):
            mapping = correspondence(before, after, protocol.patch_hw)
            rhs = mapping.valid & permuted_support(rhs, g, protocol.patch_hw)
        valid.append(direct.valid & lhs & rhs)
    common = torch.stack(valid, 1).all(1)
    if not bool(common.any(1).all()):
        raise ValueError(
            "All composite candidates and paths need common complete support"
        )
    return dict(
        maps=maps,
        transported_actions=action_steps[-1],
        transported_actions_by_prefix=torch.stack(action_steps, 2),
        valid=common,
    )


def prepare_sources(dataset, indices):
    if dataset.split != "dev" or not indices or len(set(indices)) != len(indices):
        raise ValueError("Require distinct locked DEV originals")
    items, observations, ids = [], [], []
    for index in indices:
        image, state, boxes, identifier = render_world(dataset, index, 0)
        source, _ = render(image, state, dataset.protocol, boxes)
        items.append((image, state, boxes, identifier))
        observations.append(source)
        ids.append(identifier)
    return dict(items=items, source=torch.cat(observations), ids=ids)


def build_bank(dataset, indices, sequence, candidates, *, prepared=None):
    """Render final states directly from original pixels."""
    sequence = word(sequence)
    prepared = prepare_sources(dataset, indices) if prepared is None else prepared
    if prepared["ids"] != [dataset.records[i]["id"] for i in indices]:
        raise ValueError("Prepared source originals differ from the requested query")
    if candidates.ndim != 2 or candidates.shape[-1] != 2:
        raise ValueError("Candidate actions must be [candidate,2]")
    actions = candidates[None].expand(len(indices), -1, -1).clone()
    geometry = public_geometry(actions, sequence, dataset.protocol)
    endpoints, outcomes, hashes = [], [], []
    for row, (image, source, boxes, identifier) in enumerate(prepared["items"]):
        final_intervened = states(source, sequence, dataset.protocol)[-1]
        observations, truths = [], []
        for i, a in enumerate(candidates):
            a = a[None].to(source.c)
            target = states(source.act(a), sequence, dataset.protocol)[-1]
            transported = geometry["transported_actions"][row, i : i + 1].to(source.c)
            require_same_state(target, final_intervened.act(transported))
            observation, truth = render(image, target, dataset.protocol, boxes)
            observations.append(observation)
            truths.append(truth[..., :3])
        endpoints.append(torch.cat(observations)[None])
        outcomes.append(torch.cat(truths)[None])
        h = hashlib.sha256(identifier.encode())
        h.update(digest([g.name for g in sequence]).encode())
        for name, value in (
            ("source", prepared["source"][row]),
            ("goals", outcomes[-1]),
            ("candidates", candidates),
            ("valid", geometry["valid"][row]),
        ):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
        hashes.append(dict(id=identifier, sha256=h.hexdigest()))
    return dict(
        ids=prepared["ids"],
        source=prepared["source"],
        endpoints=torch.cat(endpoints),
        truth=torch.cat(outcomes),
        actions=actions,
        original_digests=hashes,
        **geometry,
    )


def _execute(U, sequence, maps, relations, hw, *, channel=True, channel_sequence=None):
    channel_sequence = sequence if channel_sequence is None else channel_sequence
    if len(channel_sequence) != len(sequence):
        raise ValueError("Physical and channel-order words must have equal length")
    for g, mapping in zip(channel_sequence, maps):
        U = warp(U, mapping, hw)
        if channel:
            U = U @ relations[int(g)].to(U).T
    return U


def _order_control_applies(sequence):
    return tuple(g.name for g in sequence) in {
        tuple(values)
        for name, values in DECLARED_QUERIES
        if name in ORDER_CONTROL_QUERIES
    }


@torch.no_grad()
def predict_outcomes(
    model, predictor, relations, readout, source, actions, sequence, protocol, device
):
    """Predict from source pixels and public intervention sequences."""
    sequence, device = word(sequence), torch.device(device)
    source, actions = source.to(device), actions.to(device)
    geometry = public_geometry(actions, sequence, protocol)
    U = model(source).float()
    if (
        relations.shape != (4, U.shape[-1], U.shape[-1])
        or not torch.isfinite(relations).all()
    ):
        raise ValueError("Frozen relation channels must match the source carrier")
    maps, hw = geometry["maps"], model.patch_hw
    coordinate = _execute(U, sequence, maps, relations, hw, channel=False)
    connection = _execute(U, sequence, maps, relations, hw)
    outputs = {name: [] for name in METHODS}
    reverse = tuple(reversed(sequence)) if _order_control_applies(sequence) else None
    if reverse is not None:
        wrong_connection = _execute(
            U, sequence, maps, relations, hw, channel_sequence=reverse
        )
        outputs.update(wrong_order_lhs=[], wrong_order_rhs=[])
    for i in range(actions.shape[1]):
        a, transported = actions[:, i], geometry["transported_actions"][:, i]
        acted = predictor(U, a)
        initial = pure_warp(U, a, hw)
        values = dict(
            connection_lhs=predictor(connection, transported),
            connection_rhs=_execute(acted, sequence, maps, relations, hw),
            coordinate_lhs=predictor(coordinate, transported),
            coordinate_rhs=_execute(
                acted, sequence, maps, relations, hw, channel=False
            ),
            initial_Phi_lhs=pure_warp(connection, transported, hw),
            initial_Phi_rhs=_execute(initial, sequence, maps, relations, hw),
        )
        if reverse is not None:
            values.update(
                wrong_order_lhs=predictor(wrong_connection, transported),
                wrong_order_rhs=_execute(
                    acted, sequence, maps, relations, hw, channel_sequence=reverse
                ),
            )
        for name, value in values.items():
            outputs[name].append(rgb_readout(value, readout).cpu())
    return {name: torch.stack(values, 1) for name, values in outputs.items()}


def _protocol_config(protocol):
    return dict(
        family="rotation-mirror-v1",
        beta=protocol.beta,
        gamma=protocol.gamma,
        mu0=protocol.mu0,
        action_radius=protocol.action_radius,
        mean=list(protocol.mean),
        std=list(protocol.std),
        image_hw=list(protocol.image_hw),
        patch_size=protocol.patch_size,
    )


def _tensor(value, dtype, shape, label):
    try:
        raw = (
            torch.as_tensor(value, dtype=dtype)
            if dtype not in (torch.long, torch.bool)
            else torch.as_tensor(value)
        )
        if (
            tuple(raw.shape) != tuple(shape)
            or not torch.isfinite(raw).all()
            or (dtype == torch.long and raw.dtype not in (torch.int32, torch.int64))
            or (dtype == torch.bool and raw.dtype != torch.bool)
        ):
            raise ValueError(label)
        return raw.to(dtype)
    except (TypeError, ValueError, RuntimeError) as error:
        raise ValueError("Invalid composite checkpoint " + label) from error


def _same_tensor(value, expected, label):
    actual = _tensor(value, expected.dtype, expected.shape, label)
    if not torch.equal(actual, expected):
        raise ValueError(
            "Composite checkpoint scores differ from saved costs: " + label
        )


def validate_chunk(row, cfg, identity, query, expected_ids, protocol):
    """Validate a block of independent-original measurements."""
    if (
        row.get("identity") != identity
        or row.get("ids") != expected_ids
        or row.get("query") != query["name"]
        or row.get("word") != query["word"]
        or len(expected_ids) != len(set(expected_ids))
    ):
        raise ValueError("Composite checkpoint identity, word or original IDs differ")
    if row.get("row_sha256") != digest(
        {k: v for k, v in row.items() if k != "row_sha256"}
    ):
        raise ValueError("Composite decision checkpoint checksum differs")
    b = len(expected_ids)
    originals = row.get("original_digests", [])
    if (
        len(originals) != b
        or [x.get("id") for x in originals] != expected_ids
        or any(
            not isinstance(x.get("sha256"), str)
            or len(x["sha256"]) != 64
            or any(c not in "0123456789abcdef" for c in x["sha256"])
            for x in originals
        )
    ):
        raise ValueError(
            "Composite block original digests are incomplete or misaligned"
        )
    candidates = candidate_actions(protocol.action_radius, cfg["candidate_fraction"])
    _same_tensor(row.get("candidates"), candidates, "candidate grid")
    geometry = public_geometry(
        candidates[None].repeat(b, 1, 1), query["word"], protocol
    )
    _same_tensor(
        row.get("transported_actions"),
        geometry["transported_actions"],
        "transported actions",
    )
    _same_tensor(
        row.get("transported_actions_by_prefix"),
        geometry["transported_actions_by_prefix"],
        "prefix action transport",
    )
    _same_tensor(
        row.get("common_valid_patches"), geometry["valid"].sum(1), "common patch counts"
    )
    if (
        row.get("goals_per_original") != 9
        or row.get("bootstrap_unit") != "original"
        or row.get("tie_tolerance") != cfg["tie_tolerance"]
        or row.get("equal_public_support_across_all_candidates_paths_methods")
        is not True
        or row.get("true_optimal_risk_is_zero_for_candidate_goals") is not True
        or row.get("risk_and_regret_are_identical_in_this_task") is not True
    ):
        raise ValueError("Composite block lacks complete common-support task evidence")
    costs = _tensor(
        row.get("true_candidate_costs"), torch.float64, (b, 9, 9), "true costs"
    )
    if bool((costs < 0).any()) or not torch.equal(
        costs.diagonal(dim1=1, dim2=2), torch.zeros(b, 9, dtype=torch.float64)
    ):
        raise ValueError(
            "True candidate-goal costs must be nonnegative with zero self cost"
        )
    optimum = costs.min(-1).values
    optimal = costs <= optimum[..., None] + cfg["tie_tolerance"]
    _same_tensor(row.get("true_optimum_per_goal"), optimum, "true optimal risk")
    _same_tensor(
        row.get("per_goal_optimal_candidates"), optimal, "tied optimal candidates"
    )
    _same_tensor(
        row.get("per_original_optimal_action_tie_count"),
        optimal.sum(-1).double().mean(1),
        "optimal tie count",
    )
    predicted_names = set(METHODS) | {"actual_endpoint_readout"}
    if query["name"] in ORDER_CONTROL_QUERIES:
        predicted_names.update(ORDER_CONTROL["methods"])
    if set(row.get("predicted_candidate_costs", {})) != predicted_names:
        raise ValueError("Composite block has unexpected/missing internal methods")
    if set(row.get("methods", {})) != predicted_names | {
        "uniform_random_action",
        "always_zero_action",
    }:
        raise ValueError("Composite block has unexpected/missing scored methods")
    for method in predicted_names:
        predicted = _tensor(
            row["predicted_candidate_costs"][method],
            torch.float64,
            (b, 9, 9),
            "internal candidate costs",
        )
        if bool((predicted < 0).any()):
            raise ValueError("Internal squared costs must be nonnegative")
        selected = predicted.argmin(-1)
        result = row["methods"][method]
        _same_tensor(result.get("selected"), selected, method + " chosen actions")
        risk = costs.gather(-1, selected[..., None]).squeeze(-1)
        success = optimal.gather(-1, selected[..., None]).squeeze(-1)
        for metric, values in (
            ("risk", risk),
            ("regret", risk - optimum),
            ("success", success),
        ):
            _same_tensor(
                result.get("per_goal_" + metric), values, method + " per-goal " + metric
            )
            _same_tensor(
                result.get("per_original_" + metric),
                values.double().mean(1),
                method + " per-original " + metric,
            )
    for method, risk, success in (
        ("uniform_random_action", costs.mean(-1), optimal.double().mean(-1)),
        ("always_zero_action", costs[..., 4], optimal[..., 4].double()),
    ):
        for metric, values in (
            ("risk", risk),
            ("regret", risk - optimum),
            ("success", success),
        ):
            _same_tensor(
                row["methods"][method].get("per_original_" + metric),
                values.mean(1),
                method + " " + metric,
            )
    agreement = (
        torch.tensor(row["methods"]["connection_lhs"]["selected"])
        .eq(torch.tensor(row["methods"]["connection_rhs"]["selected"]))
        .double()
        .mean(1)
    )
    _same_tensor(
        row.get("per_original_path_action_agreement"),
        agreement,
        "path action agreement",
    )
    return row


def _query_result(pieces, query):
    result = aggregate(pieces)
    if query["name"] in ORDER_CONTROL_QUERIES:
        for path in ("lhs", "rhs"):
            wrong, right = (
                result["methods"]["wrong_order_" + path],
                result["methods"]["connection_" + path],
            )
            differences = torch.tensor(
                wrong["regret"]["per_original"], dtype=torch.float64
            ) - torch.tensor(right["regret"]["per_original"], dtype=torch.float64)
            result["paired_regret_reductions"][
                "wrong_order_" + path + "_minus_connection_" + path
            ] = interval(differences)
    ids = [identifier for row in pieces for identifier in row["ids"]]
    hashes = [value for row in pieces for value in row["original_digests"]]
    if len(ids) != len(set(ids)):
        raise ValueError("An original occurs more than once in a composite query")
    result.update(
        ids=ids,
        query=query["name"],
        word=query["word"],
        physical_query_sha256=digest(hashes),
    )
    reference = result["paired_regret_reductions"][
        "uniform_random_action_minus_actual_endpoint_readout"
    ]
    result["actual_endpoint_readout_qualification"] = dict(
        lower_true_risk_than_uniform_random=bool(reference["lower"] > 0),
        paired_random_minus_endpoint_regret=reference,
        actual_endpoint_is_not_assumed_optimal=True,
    )
    return result


def _query_record(path, result):
    return dict(
        file=path.name,
        file_sha256=file_sha256(path),
        word=result["word"],
        physical_query_sha256=result["physical_query_sha256"],
        independent_originals=len(result["ids"]),
        methods={
            m: {k: v["mean"] for k, v in scores.items()}
            for m, scores in result["methods"].items()
        },
        actual_endpoint_readout_qualification=result[
            "actual_endpoint_readout_qualification"
        ],
    )


def run(cfg, base, payload, output, device, progress):
    validate_config(cfg)
    if base not in cfg["bases"]:
        raise ValueError("Base was not predeclared")
    ds, output, device = payload["dataset"], Path(output), torch.device(device)
    if ds.split != "dev" or ds.cfg["seed"] != cfg["seed"]:
        raise ValueError(
            "Use the completed seed0 action model's original DEV partition"
        )
    for key in ("model", "predictor"):
        payload[key].eval().requires_grad_(False)
    frozen = mechanisms_digest(payload)
    count = cfg["dev_originals"]
    indices = select_indices(ds, count, cfg["seed"] + 8401, balanced=True)
    inventory = validate_originals(ds, indices, progress)
    runtime = runtime_identity(device)
    source_inventory, physical_protocol = sources(), _protocol_config(ds.protocol)
    identity = digest(
        dict(
            config=cfg,
            inputs=payload["identity"],
            sources=source_inventory,
            runtime=runtime,
            selected_originals=inventory,
            frozen=frozen,
            physical_protocol=physical_protocol,
        )
    )
    output.mkdir(parents=True, exist_ok=True)
    identity_path = output / "identity.json"
    if (
        identity_path.exists()
        and json.loads(identity_path.read_text("utf-8")) != identity
    ):
        raise ValueError(
            "Composite resume identity differs (config, inputs, code, runtime or originals)"
        )
    if not identity_path.exists() and (
        (output / "checks.json").exists() or (output / "decisions").exists()
    ):
        raise ValueError("Refuse unidentified pre-existing composite results")
    write_json(identity_path, identity)
    candidates = candidate_actions(ds.protocol.action_radius, cfg["candidate_fraction"])
    zero_index = torch.where(candidates.eq(0).all(1))[0].item()
    report = dict(
        state="running",
        phase="composite_decisions",
        base=base,
        identity=identity,
        input_identity=payload["identity"],
        config=cfg,
        runtime=runtime,
        frozen_before=frozen,
        source_hashes=source_inventory,
        physical_protocol=physical_protocol,
        selected_DEV_originals=inventory,
        selected_DEV_originals_sha256=digest(inventory),
        started_utc=utc(),
        queries={},
        task=dict(
            prediction="Phi_{a^w}(Gamma_w U), Gamma_w(Phi_a U)",
            action_transport="a_0=a; a_i=G_{g_i}^{-1} a_{i-1}",
            word_execution="g1 then g2 then ...; R_gK ... R_g1; preserve all spatial transports",
            source_predictions_before_candidate_endpoint_render=True,
            all_candidates_are_goals=True,
            independent_unit="original",
            no_refitting=True,
            composites_in_Phi_training=False,
            official_TEST_used=False,
        ),
    )
    write_json(output / "checks.json", report)
    for query in cfg["queries"]:
        name, sequence = query["name"], word(query["word"])
        pieces, ids, hashes = [], [], []
        for start in range(0, count, cfg["batch_size"]):
            selected = indices[start : start + cfg["batch_size"]]
            expected_ids = [ds.records[i]["id"] for i in selected]
            part = output / "decisions" / name / ("originals-%06d.json" % start)
            progress(
                dict(
                    phase="composite_decisions",
                    query=name,
                    word=query["word"],
                    originals=start,
                    total_originals=count,
                    goals_per_original=9,
                    updated_utc=utc(),
                )
            )
            if part.exists():
                row = json.loads(part.read_text("utf-8"))
            else:
                prepared = prepare_sources(ds, selected)
                actions = candidates[None].expand(len(selected), -1, -1).clone()

                predicted = predict_outcomes(
                    payload["model"],
                    payload["predictor"],
                    payload["relations"],
                    payload["readout"],
                    prepared["source"],
                    actions,
                    sequence,
                    ds.protocol,
                    device,
                )
                bank = build_bank(ds, selected, sequence, candidates, prepared=prepared)
                endpoint, reference = bank["endpoints"].flatten(0, 1), []
                with (
                    torch.no_grad(),
                    torch.autocast(device_type=device.type, enabled=False),
                ):
                    for offset in range(0, len(endpoint), cfg["encoder_batch_size"]):
                        U = payload["model"](
                            endpoint[offset : offset + cfg["encoder_batch_size"]].to(
                                device
                            )
                        )
                        reference.append(rgb_readout(U, payload["readout"]).cpu())
                predicted["actual_endpoint_readout"] = torch.cat(reference).reshape_as(
                    bank["truth"]
                )
                row = score_decisions(
                    predicted,
                    bank["truth"],
                    bank["valid"],
                    zero_index=zero_index,
                    tie_tolerance=cfg["tie_tolerance"],
                )
                row.update(
                    identity=identity,
                    ids=bank["ids"],
                    query=name,
                    word=query["word"],
                    original_digests=bank["original_digests"],
                    candidates=candidates.tolist(),
                    transported_actions=bank["transported_actions"].tolist(),
                    transported_actions_by_prefix=bank[
                        "transported_actions_by_prefix"
                    ].tolist(),
                    common_valid_patches=bank["valid"].sum(1).tolist(),
                    equal_public_support_across_all_candidates_paths_methods=True,
                    true_optimal_risk_is_zero_for_candidate_goals=True,
                    risk_and_regret_are_identical_in_this_task=True,
                    predicted_candidate_costs={
                        method: goal_costs(value, bank["truth"], bank["valid"]).tolist()
                        for method, value in predicted.items()
                    },
                )
                row["row_sha256"] = digest(row)
                write_json(part, row)
                del prepared, bank, endpoint, reference, predicted
            validate_chunk(row, cfg, identity, query, expected_ids, ds.protocol)
            pieces.append(row)
            ids.extend(row["ids"])
            hashes.extend(row["original_digests"])
        result = _query_result(pieces, query)
        path = output / ("query-" + name + ".json")
        write_json(path, result)
        report["queries"][name] = _query_record(path, result)
        write_json(output / "checks.json", report)
    after = mechanisms_digest(payload)
    if after != frozen or any(
        p.grad is not None
        for key in ("model", "predictor")
        for p in payload[key].parameters()
    ):
        raise ValueError("Frozen E/R/Phi/q changed during composite evaluation")
    report.update(
        state="completed",
        phase="done",
        completed_utc=utc(),
        frozen_after=after,
        frozen_bitwise_unchanged=True,
    )
    write_json(output / "checks.json", report)
    return report


def checked_results(root, cfg):
    """Load and validate the complete set of query blocks."""
    from worldrep.data.controlled.dataset import build_protocol

    validate_config(cfg)
    root, reports, results = Path(root), {}, {}
    for base in cfg["bases"]:
        directory = root / base
        report = json.loads((directory / "checks.json").read_text("utf-8"))
        if (
            report.get("state") != "completed"
            or report.get("phase") != "done"
            or report.get("frozen_bitwise_unchanged") is not True
            or report.get("frozen_before") != report.get("frozen_after")
            or report.get("base") != base
            or report.get("config") != cfg
            or report.get("source_hashes") != sources()
        ):
            raise ValueError(
                "Complete every declared unchanged composite base before export"
            )
        inventory = report.get("selected_DEV_originals", [])
        ids = [row.get("id") for row in inventory]
        if (
            len(ids) != cfg["dev_originals"]
            or len(set(ids)) != len(ids)
            or any(
                not isinstance(identifier, str) or not identifier for identifier in ids
            )
            or digest(inventory) != report.get("selected_DEV_originals_sha256")
        ):
            raise ValueError(
                "Completed composite original cohort is incomplete or changed"
            )
        identity = digest(
            dict(
                config=cfg,
                inputs=report["input_identity"],
                sources=report["source_hashes"],
                runtime=report["runtime"],
                selected_originals=inventory,
                frozen=report["frozen_before"],
                physical_protocol=report["physical_protocol"],
            )
        )
        if (
            identity != report.get("identity")
            or json.loads((directory / "identity.json").read_text("utf-8")) != identity
        ):
            raise ValueError("Completed composite study identity differs")
        protocol = build_protocol(dict(protocol=report["physical_protocol"]))
        names = {query["name"] for query in cfg["queries"]}
        if set(report.get("queries", {})) != names:
            raise ValueError("Composite completion report has missing or extra queries")
        if {path.name for path in directory.glob("query-*.json")} != {
            "query-" + name + ".json" for name in names
        }:
            raise ValueError("Composite output has missing or unexpected query files")
        decisions = directory / "decisions"
        if {path.name for path in decisions.iterdir()} != names:
            raise ValueError(
                "Composite output has missing or unexpected decision directories"
            )
        reports[base], results[base] = report, {}
        for query in cfg["queries"]:
            name = query["name"]
            block_directory = decisions / name
            starts = list(range(0, cfg["dev_originals"], cfg["batch_size"]))
            expected_names = {"originals-%06d.json" % start for start in starts}
            actual_paths = list(block_directory.iterdir())
            if {path.name for path in actual_paths} != expected_names or any(
                not path.is_file() or path.is_symlink() for path in actual_paths
            ):
                raise ValueError(
                    "Composite query lacks the exact complete original-block set"
                )
            pieces = []
            for start in starts:
                row = json.loads(
                    (block_directory / ("originals-%06d.json" % start)).read_text(
                        "utf-8"
                    )
                )
                expected_ids = ids[start : start + cfg["batch_size"]]
                pieces.append(
                    validate_chunk(row, cfg, identity, query, expected_ids, protocol)
                )
            reconstructed = _query_result(pieces, query)
            path = directory / ("query-" + name + ".json")
            saved = json.loads(path.read_text("utf-8"))
            if saved != reconstructed:
                raise ValueError(
                    "Saved composite query differs from independently rebuilt blocks"
                )
            if report["queries"][name] != _query_record(path, reconstructed):
                raise ValueError("Composite completion record differs from its query")
            results[base][name] = reconstructed
    return reports, results


def summarize(root, cfg):
    """Summarize paired methods and bases over independent originals."""
    validate_config(cfg)
    root = Path(root)
    reports, results = checked_results(root, cfg)
    summary = dict(
        state="completed", config=cfg, queries={}, created_utc=utc(), PDF_updated=False
    )
    for query in cfg["queries"]:
        name = query["name"]
        rows = {base: results[base][name] for base in cfg["bases"]}
        first = next(iter(rows.values()))
        if any(
            row["ids"] != first["ids"]
            or row["physical_query_sha256"] != first["physical_query_sha256"]
            for row in rows.values()
        ):
            raise ValueError(
                "Composite comparisons require identical originals and physical endpoints"
            )
        contrasts = {}
        if "joint" in rows:
            for control in ("zero", "anchor"):
                if control not in rows:
                    continue
                for path in ("lhs", "rhs"):
                    method = "connection_" + path
                    c, p = (
                        rows[control]["methods"][method],
                        rows["joint"]["methods"][method],
                    )
                    risk_delta = torch.tensor(
                        c["risk"]["per_original"], dtype=torch.float64
                    ) - torch.tensor(p["risk"]["per_original"], dtype=torch.float64)
                    success_delta = torch.tensor(
                        p["success"]["per_original"], dtype=torch.float64
                    ) - torch.tensor(c["success"]["per_original"], dtype=torch.float64)
                    contrasts["joint_vs_" + control + "_" + path] = dict(
                        paired_absolute_risk_reduction=interval(risk_delta),
                        paired_success_difference=interval(success_delta),
                        bootstrap_unit="original",
                    )
        summary["queries"][name] = dict(
            word=query["word"],
            physical_query_sha256=first["physical_query_sha256"],
            independent_originals=first["independent_originals"],
            goals_per_original=9,
            bases={
                base: {
                    "methods": {
                        method: {
                            metric: {
                                k: v for k, v in values.items() if k != "per_original"
                            }
                            for metric, values in scores.items()
                        }
                        for method, scores in row["methods"].items()
                    },
                    "paired_regret_reductions": row["paired_regret_reductions"],
                    "actual_endpoint_readout_qualification": row[
                        "actual_endpoint_readout_qualification"
                    ],
                }
                for base, row in rows.items()
            },
            cross_base_contrasts=contrasts,
        )
        print(
            name,
            " | ".join(
                base
                + " success %.2f%% risk %.6g"
                % (
                    100 * row["methods"]["connection_lhs"]["success"]["mean"],
                    row["methods"]["connection_lhs"]["risk"]["mean"],
                )
                for base, row in rows.items()
            ),
        )
    write_json(root / "summary.json", summary)
    return summary
