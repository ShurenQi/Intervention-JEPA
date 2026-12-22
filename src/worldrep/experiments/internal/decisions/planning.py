"""Goal-conditioned action choice with frozen Gamma, Phi and q.

Tensor axes are original, candidate or goal, patch, and RGB channel.
Statistical resampling uses independent originals."""

import hashlib

import torch

from worldrep.data.controlled.protocol import RigidPrimitive as P
from worldrep.data.controlled.protocol import State
from worldrep.data.controlled.protocol import correspondence
from worldrep.data.controlled.protocol import render
from worldrep.data.controlled.protocol import transport_action
from worldrep.data.controlled.protocol import warp
from worldrep.data.controlled.actions import path_support
from worldrep.data.controlled.actions import require_same_state
from worldrep.data.controlled.actions import render_world
from worldrep.models.dynamics import pure_warp


METHODS = (
    "connection_lhs",
    "connection_rhs",
    "coordinate_lhs",
    "coordinate_rhs",
    "initial_Phi_lhs",
    "initial_Phi_rhs",
)


def candidate_actions(radius, fraction=0.6):
    if not 0 < float(radius) or not 0 < float(fraction) <= 1:
        raise ValueError(
            "Require positive support radius and candidate fraction in (0,1]"
        )
    values = [-float(radius) * fraction, 0.0, float(radius) * fraction]
    return torch.tensor([(x, y) for y in values for x in values], dtype=torch.float32)


def public_geometry(actions, g, protocol):
    """Construct candidate geometry for the declared intervention."""
    if (
        not isinstance(g, P)
        or actions.ndim != 3
        or actions.shape[-1] != 2
        or not actions.is_floating_point()
        or not torch.isfinite(actions).all()
        or actions.requires_grad
        or not actions.shape[0]
        or not actions.shape[1]
        or bool((actions.abs() > protocol.action_radius + 1e-7).any())
    ):
        raise ValueError("Expected finite, supported [original,candidate,2] actions")
    b, k, _ = actions.shape
    source = State.initial(
        actions.new_zeros(b, 2),
        torch.eye(2, device=actions.device, dtype=actions.dtype)[None].expand(b, 2, 2),
    )
    sg = source.intervene(g, protocol)
    intervention = correspondence(source, sg, protocol.patch_hw)
    transported, valid = [], []
    for i in range(k):
        a = actions[:, i]
        ag = transport_action(a, g, protocol)
        sa, star = source.act(a), sg.act(ag)
        other = sa.intervene(g, protocol)
        require_same_state(star, other)
        ga = correspondence(source, sa, protocol.patch_hw)
        gga = correspondence(sg, star, protocol.patch_hw)
        gag = correspondence(sa, other, protocol.patch_hw)
        direct = correspondence(source, star, protocol.patch_hw, (sa, sg))
        valid.append(
            direct.valid
            & path_support(intervention, gga, protocol.patch_hw)
            & path_support(ga, gag, protocol.patch_hw, primitive=g)
        )
        transported.append(ag)
    common = torch.stack(valid, 1).all(1)
    if not bool(common.any(1).all()):
        raise ValueError("All candidates and both paths need a nonempty common region")
    return intervention, torch.stack(transported, 1), common


def build_bank(dataset, indices, g, candidates):
    """Render candidate endpoints from the same original and starting state.

    Each candidate supplies one observed goal, with equal weight across goals."""
    if dataset.split != "dev" or not indices or len(set(indices)) != len(indices):
        raise ValueError("Require distinct held-out DEV originals")
    if candidates.ndim != 2 or candidates.shape[-1] != 2:
        raise ValueError("Candidate grid must be [K,2]")
    p = dataset.protocol
    sources, endpoints, truths, ids, hashes = [], [], [], [], []
    for index in indices:
        image, state, boxes, identifier = render_world(dataset, index, 0)
        source, _ = render(image, state, p, boxes)
        sg = state.intervene(g, p)
        targets, outcomes = [], []
        for a in candidates:
            a = a[None].to(state.c)
            ag = transport_action(a, g, p)
            star = state.act(a).intervene(g, p)
            require_same_state(star, sg.act(ag))
            observation, truth = render(image, star, p, boxes)
            targets.append(observation)
            outcomes.append(truth[..., :3])
        sources.append(source)
        endpoints.append(torch.cat(targets)[None])
        truths.append(torch.cat(outcomes)[None])
        ids.append(identifier)
        digest = hashlib.sha256(identifier.encode())
        for name, value in (
            ("source", source),
            ("goals", truths[-1]),
            ("candidates", candidates),
        ):
            digest.update(name.encode())
            digest.update(value.contiguous().numpy().tobytes())
        hashes.append(dict(id=identifier, sha256=digest.hexdigest()))
    actions = candidates[None].expand(len(indices), -1, -1).clone()
    _, ag, common = public_geometry(actions, g, p)
    return dict(
        ids=ids,
        source=torch.cat(sources),
        endpoints=torch.cat(endpoints),
        truth=torch.cat(truths),
        actions=actions,
        transported_actions=ag,
        valid=common,
        original_digests=hashes,
    )


def rgb_readout(features, coefficients):
    if (
        coefficients.shape != (features.shape[-1] + 1, 3)
        or not torch.isfinite(coefficients).all()
    ):
        raise ValueError("Frozen q_RGB must have finite [channels+1,3] coefficients")
    q = coefficients.to(features)
    return features @ q[:-1] + q[-1]


@torch.no_grad()
def predict_outcomes(
    model, predictor, relations, readout, source, actions, g, protocol, device
):
    """Predict candidate outcomes from the source and public actions."""
    device = torch.device(device)
    source, actions = source.to(device), actions.to(device)
    mapping, transported, _ = public_geometry(actions, g, protocol)
    U = model(source).float()
    if relations.shape != (4, U.shape[-1], U.shape[-1]):
        raise ValueError("Relation channels differ from the actual carrier")
    matrix = relations[int(g)].to(U)
    coordinate = warp(U, mapping, model.patch_hw)
    connection = coordinate @ matrix.T
    outputs = {name: [] for name in METHODS}
    for i in range(actions.shape[1]):
        a, ag = actions[:, i], transported[:, i]
        acted = predictor(U, a)
        acted_coordinate = pure_warp(U, a, model.patch_hw)
        values = dict(
            connection_lhs=predictor(connection, ag),
            connection_rhs=warp(acted, mapping, model.patch_hw) @ matrix.T,
            coordinate_lhs=predictor(coordinate, ag),
            coordinate_rhs=warp(acted, mapping, model.patch_hw),
            initial_Phi_lhs=pure_warp(connection, ag, model.patch_hw),
            initial_Phi_rhs=warp(acted_coordinate, mapping, model.patch_hw) @ matrix.T,
        )
        for name, value in values.items():
            outputs[name].append(rgb_readout(value, readout).cpu())
    return {name: torch.stack(values, 1) for name, values in outputs.items()}


def goal_costs(predicted, goals, valid):
    """Evaluate every goal and candidate on their common visible region."""
    if (
        predicted.ndim != 4
        or goals.ndim != 4
        or predicted.shape[0] != goals.shape[0]
        or predicted.shape[2:] != goals.shape[2:]
        or predicted.shape[-1] != 3
        or valid.shape != (predicted.shape[0], predicted.shape[2])
        or valid.dtype != torch.bool
        or not bool(valid.any(1).all())
        or not torch.isfinite(predicted).all()
        or not torch.isfinite(goals).all()
    ):
        raise ValueError(
            "Expected finite RGB banks and one common Boolean patch support"
        )

    delta = predicted.double()[:, None] - goals.double()[:, :, None]
    error = delta.square().mean(-1)
    return (error * valid[:, None, None]).sum(-1) / valid.sum(1)[:, None, None]


def choose_actions(predicted, goals, valid):
    """Choose candidate actions from predicted outcome costs."""
    return goal_costs(predicted, goals, valid).argmin(-1)


def score_decisions(predicted, truth, valid, *, zero_index, tie_tolerance=1e-12):
    """Compute physical risk and regret for the selected actions.

    Accuracy accepts any equal-cost optimal action."""
    if (
        tie_tolerance < 0
        or not isinstance(zero_index, int)
        or not 0 <= zero_index < truth.shape[1]
    ):
        raise ValueError("Invalid fixed tie tolerance or zero action")
    costs = goal_costs(truth, truth, valid)
    optimum = costs.min(-1).values
    optimal = costs <= optimum[..., None] + tie_tolerance
    result = {}
    for name, values in predicted.items():
        if values.shape != truth.shape:
            raise ValueError(
                "Every decision method must predict the identical candidate bank"
            )
        selected = choose_actions(values, truth, valid)
        risk = costs.gather(-1, selected[..., None]).squeeze(-1)
        correct = optimal.gather(-1, selected[..., None]).squeeze(-1)
        result[name] = dict(
            selected=selected.tolist(),
            per_original_risk=risk.mean(1).tolist(),
            per_original_regret=(risk - optimum).mean(1).tolist(),
            per_original_success=correct.double().mean(1).tolist(),
            per_goal_risk=risk.tolist(),
            per_goal_regret=(risk - optimum).tolist(),
            per_goal_success=correct.tolist(),
        )
    random_risk = costs.mean(-1)
    zero_risk = costs[..., zero_index]
    for name, risk, success in (
        ("uniform_random_action", random_risk, optimal.double().mean(-1)),
        ("always_zero_action", zero_risk, optimal[..., zero_index].double()),
    ):
        result[name] = dict(
            per_original_risk=risk.mean(1).tolist(),
            per_original_regret=(risk - optimum).mean(1).tolist(),
            per_original_success=success.mean(1).tolist(),
        )
    agreement = None
    if "connection_lhs" in result and "connection_rhs" in result:
        agreement = (
            torch.tensor(result["connection_lhs"]["selected"])
            .eq(torch.tensor(result["connection_rhs"]["selected"]))
            .double()
            .mean(1)
            .tolist()
        )
    return dict(
        methods=result,
        per_original_path_action_agreement=agreement,
        true_candidate_costs=costs.tolist(),
        per_goal_optimal_candidates=optimal.tolist(),
        per_original_optimal_action_tie_count=optimal.sum(-1).double().mean(1).tolist(),
        true_optimum_per_goal=optimum.tolist(),
        tie_tolerance=tie_tolerance,
        goals_per_original=truth.shape[1],
        bootstrap_unit="original",
        goal_definition="Observed target-view linear-RGB patch means; all candidate goals equally weighted",
        actual_endpoint_readout_is_reference_not_risk_lower_bound=True,
    )
