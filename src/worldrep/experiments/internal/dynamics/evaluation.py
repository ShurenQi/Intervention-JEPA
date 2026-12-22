"""Action prediction and intervention-square evaluation."""

import hashlib
import time

import torch

from worldrep.data.controlled.protocol import RigidPrimitive as P
from worldrep.data.controlled.protocol import SamplingMap
from worldrep.data.controlled.protocol import warp
from worldrep.experiments.internal.metrics import paired_interval
from worldrep.experiments.internal.metrics import target_variance
from worldrep.data.controlled.actions import build_action_sample
from worldrep.data.controlled.actions import square_sample
from worldrep.data.controlled.actions import mapping_for_action
from worldrep.data.controlled.actions import collate
from worldrep.data.controlled.actions import data_digest
from worldrep.experiments.internal.representation.identity import tensor_digest


def _module_digest(module):
    return tensor_digest(list(module.state_dict().items()))


def _interval(values, seed):
    return paired_interval(values, 1000, 0.95, seed) if len(values) >= 2 else None


def _feature_risk(prediction, target, valid):
    error = (prediction.double() - target.double()).square().sum(-1)
    mask = valid.double()
    return (error * mask).sum(1) / mask.sum(1)


def _task_risk(prediction, truth, valid, annotated):
    error = (prediction.double() - truth.double()).square()
    mask = valid.double()
    rgb = (error[..., :3].mean(-1) * mask).sum(1) / mask.sum(1)
    box = (error[annotated, :, 3] * mask[annotated]).sum(1) / mask[annotated].sum(1)
    return rgb, box


def _score(predictions, target, truth, valid, boxes, heads, ids, comparisons):
    """Score matched paths against one endpoint on a common visible region."""
    predictions = {
        name: value.detach().float().cpu() for name, value in predictions.items()
    }
    target, truth = target.detach().float().cpu(), truth.detach().float().cpu()
    valid, annotated = valid.detach().bool().cpu(), boxes.detach().bool().cpu()
    if valid.shape != target.shape[:2] or torch.any(valid.sum(1) == 0):
        raise ValueError("Each scored original needs a nonempty common region")
    if len(ids) != len(target) or len(set(ids)) != len(ids):
        raise ValueError("Scoring requires unique IDs aligned with tensor rows")
    if truth.shape != (*target.shape[:2], 4) or annotated.shape != (len(target),):
        raise ValueError("Expected real RGB/box outcomes and annotation flags")
    if not torch.isfinite(truth).all() or any(
        value.shape != target.shape or not torch.isfinite(value).all()
        for value in list(predictions.values()) + [target]
    ):
        raise ValueError("Scored carriers must have matching shape and finite values")
    variance = target_variance(target, valid)
    feature_risks = {
        name: _feature_risk(value, target, valid) for name, value in predictions.items()
    }
    feature_paths = {
        name: dict(
            feature_SSE=float(risk.mean()),
            normalized_feature_SSE=(
                float(risk.mean()) / variance if variance > 0 else None
            ),
            per_original_feature_SSE=risk.tolist(),
            ids=list(ids),
        )
        for name, risk in feature_risks.items()
    }
    feature_comparisons = {
        name: _interval(feature_risks[left] - feature_risks[right], 8100 + i)
        for i, (name, left, right) in enumerate(comparisons)
    }
    readouts = {}
    for probe, coefficients in heads.items():
        coefficients = coefficients.detach().double().cpu()
        if (
            coefficients.shape != (target.shape[-1] + 1, 4)
            or not torch.isfinite(coefficients).all()
        ):
            raise ValueError("Fixed TRAIN probe does not match the carrier")
        risks, paths = {}, {}
        for name, value in predictions.items():
            predicted = value.double() @ coefficients[:-1] + coefficients[-1]
            rgb, box = _task_risk(predicted, truth, valid, annotated)
            risks[name] = (rgb, box)
            paths[name] = dict(
                RGB_MSE=float(rgb.mean()),
                box_MSE=float(box.mean()) if len(box) else None,
                per_original_RGB_MSE=rgb.tolist(),
                per_original_box_MSE=box.tolist() if len(box) else None,
                ids=list(ids),
                box_ids=[
                    identity
                    for identity, exists in zip(ids, annotated.tolist())
                    if exists
                ],
            )
        task_comparisons = {}
        for i, (name, left, right) in enumerate(comparisons):
            rgb, box = (
                risks[left][0] - risks[right][0],
                risks[left][1] - risks[right][1],
            )
            task_comparisons[name] = dict(
                RGB_difference=float(rgb.mean()),
                RGB_CI95=_interval(rgb, 8200 + i),
                box_difference=float(box.mean()) if len(box) else None,
                box_CI95=_interval(box, 8300 + i),
            )
        readouts[probe] = dict(paths=paths, comparisons=task_comparisons)
    return dict(
        feature_paths=feature_paths,
        feature_comparisons=feature_comparisons,
        readouts=readouts,
        target_spatial_variance=variance,
        scope=dict(
            originals=len(ids),
            annotated_originals=int(annotated.sum()),
            valid_patches_each=valid.sum(1).tolist(),
            same_q_across_paths=True,
            same_mask_across_paths=True,
            clipped_for_scoring=False,
            bootstrap_unit="original",
            oracle_not_guaranteed_task_lower_bound=True,
        ),
    )


def _mapping(batch, prefix, device):
    return SamplingMap(
        batch[prefix + "_grid"].to(device), batch[prefix + "_valid"].to(device)
    )


def _joined(records):
    value = "\n".join(row["id"] + ":" + row["sha256"] for row in records)
    return hashlib.sha256(value.encode()).hexdigest()


def _action_evaluation(model, predictor, heads, dataset, indices, device, micro_batch):
    batch = collate([build_action_sample(dataset, index) for index in indices])
    action = batch["action"]
    shuffled = action.roll(1, 0)
    shuffled_map = mapping_for_action(shuffled, model.patch_hw)
    batch.update(
        shuffled_action=shuffled,
        shuffled_grid=shuffled_map.grid,
        shuffled_valid=shuffled_map.valid,
    )
    valid = batch["score_valid"] & shuffled_map.valid
    if torch.any(valid.sum(1) == 0):
        raise ValueError("No shared true/reverse/shuffled/zero observable patch")
    names = (
        "oracle",
        "coordinate",
        "Phi",
        "wrong_action",
        "reverse_action",
        "zero_action",
    )
    predictions = {name: [] for name in names}
    for start in range(0, len(indices), micro_batch):
        sl = slice(start, start + micro_batch)
        source = model(batch["source"][sl].to(device))
        a = action[sl].to(device)
        candidates = dict(
            Phi=a,
            wrong_action=shuffled[sl].to(device),
            reverse_action=batch["wrong_action"][sl].to(device),
            zero_action=batch["zero_action"][sl].to(device),
        )
        values = dict(
            oracle=model(batch["acted"][sl].to(device)),
            coordinate=warp(
                source, mapping_for_action(a, model.patch_hw), model.patch_hw
            ),
            **{
                name: predictor(source, candidate)
                for name, candidate in candidates.items()
            },
        )
        for name, value in values.items():
            predictions[name].append(value.cpu())
    predictions = {name: torch.cat(value) for name, value in predictions.items()}
    comparisons = [
        (name + "_minus_Phi", name, "Phi")
        for name in ("coordinate", "wrong_action", "reverse_action", "zero_action")
    ]
    comparisons.append(("Phi_minus_oracle", "Phi", "oracle"))
    result = _score(
        predictions,
        predictions["oracle"],
        batch["truth_action"],
        valid,
        batch["boxes"],
        heads,
        batch["ids"],
        comparisons,
    )
    result.update(
        actual_actions=action.tolist(),
        shuffled_actions=shuffled.tolist(),
        shuffled_from_ids=list(batch["ids"][-1:]) + list(batch["ids"][:-1]),
        candidate_controls="true, opposite(-a), full fixed DEV roll(1), zero; map recomputed from each candidate",
        query_sha256=data_digest(batch)["sha256"],
    )
    return result


def _square_evaluation(
    model, predictor, R, heads, dataset, indices, g, device, micro_batch
):
    names = (
        "oracle",
        "lhs",
        "rhs",
        "oracle_action_from_true_intervened",
        "coordinate_lhs",
        "coordinate_rhs",
        "wrong_R_lhs",
        "wrong_R_rhs",
    )
    predictions = {name: [] for name in names}
    outcomes, masks, annotated, identities, hashes = [], [], [], [], []
    matrix = R[int(g)].to(device)
    wrong = R[(int(g) + 1) % 4].to(device)
    for start in range(0, len(indices), micro_batch):
        samples = [
            square_sample(dataset, index, g)
            for index in indices[start : start + micro_batch]
        ]
        batch = collate(samples)
        hashes.extend(data_digest(batch)["original_sha256"])
        U = model(batch["source"].to(device))
        Ug = model(batch["intervened"].to(device))
        action, transported = batch["action"].to(device), batch[
            "transported_action"
        ].to(device)
        gamma_source = warp(U, _mapping(batch, "intervention", device), model.patch_hw)
        predicted_action = predictor(U, action)
        gamma_action = warp(
            predicted_action,
            _mapping(batch, "after_action_intervention", device),
            model.patch_hw,
        )
        values = dict(
            oracle=model(batch["star"].to(device)),
            lhs=predictor(gamma_source @ matrix.T, transported),
            rhs=gamma_action @ matrix.T,
            oracle_action_from_true_intervened=predictor(Ug, transported),
            coordinate_lhs=predictor(gamma_source, transported),
            coordinate_rhs=gamma_action,
            wrong_R_lhs=predictor(gamma_source @ wrong.T, transported),
            wrong_R_rhs=gamma_action @ wrong.T,
        )
        for name, value in values.items():
            predictions[name].append(value.cpu())
        outcomes.append(batch["truth_star"])
        masks.append(batch["square_valid"])
        annotated.append(batch["boxes"])
        identities.extend(batch["ids"])
    predictions = {name: torch.cat(value) for name, value in predictions.items()}
    valid = torch.cat(masks)
    comparisons = [
        ("coordinate_lhs_minus_lhs", "coordinate_lhs", "lhs"),
        ("coordinate_rhs_minus_rhs", "coordinate_rhs", "rhs"),
        ("wrong_R_lhs_minus_lhs", "wrong_R_lhs", "lhs"),
        ("wrong_R_rhs_minus_rhs", "wrong_R_rhs", "rhs"),
        ("lhs_minus_oracle", "lhs", "oracle"),
        ("rhs_minus_oracle", "rhs", "oracle"),
        (
            "oracle_action_from_true_intervened_minus_oracle",
            "oracle_action_from_true_intervened",
            "oracle",
        ),
    ]
    result = _score(
        predictions,
        predictions["oracle"],
        torch.cat(outcomes),
        valid,
        torch.cat(annotated),
        heads,
        identities,
        comparisons,
    )
    discrepancy = {}
    variance = result["target_spatial_variance"]
    for prefix, left, right in (
        ("R", "lhs", "rhs"),
        ("coordinate", "coordinate_lhs", "coordinate_rhs"),
        ("wrong_R", "wrong_R_lhs", "wrong_R_rhs"),
    ):
        risk = _feature_risk(predictions[left], predictions[right], valid)
        discrepancy[prefix] = dict(
            feature_SSE=float(risk.mean()),
            normalized_feature_SSE=(
                float(risk.mean()) / variance if variance > 0 else None
            ),
            per_original_feature_SSE=risk.tolist(),
            interpretation="Small path discrepancy alone does not establish true endpoint accuracy",
        )
    result.update(
        path_discrepancies=discrepancy,
        query_sha256=_joined(hashes),
        primitive=g.name,
        transported_action_rule="G_g inverse times a",
        wrong_R_scope="Wrong channel slot; the physical geometry stays correct",
        direct_real_endpoint_both_paths_checked=True,
        complete_two_path_interpolation_support=True,
    )
    return result


@torch.no_grad()
def evaluate_actions(
    model, predictor, R, heads, dataset, indices, device, micro_batch=32
):
    """Evaluate frozen action predictors on matched development queries."""
    if dataset.split != "dev" or len(indices) < 2 or len(set(indices)) != len(indices):
        raise ValueError("Action evaluation needs distinct held-out DEV originals")
    if not isinstance(micro_batch, int) or micro_batch < 1:
        raise ValueError("Evaluation micro batch must be positive")
    if not heads:
        raise ValueError("Require fixed TRAIN readout coefficients")
    if R.shape != (4, model.channels, model.channels) or not torch.isfinite(R).all():
        raise ValueError("Expected four finite rigid channel operators")
    device = torch.device(device)
    started = time.perf_counter()
    before = (
        _module_digest(model),
        _module_digest(predictor),
        tensor_digest([("R", R)]),
    )
    modes = [
        (module, module.training)
        for root in (model, predictor)
        for module in root.modules()
    ]
    rng = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        model.eval()
        predictor.eval()
        matrices = R.detach().float().cpu()
        with torch.autocast(device_type=device.type, enabled=False):
            actions = _action_evaluation(
                model, predictor, heads, dataset, indices, device, micro_batch
            )
            squares = {
                g.name: _square_evaluation(
                    model,
                    predictor,
                    matrices,
                    heads,
                    dataset,
                    indices,
                    g,
                    device,
                    micro_batch,
                )
                for g in P
            }
        after = (
            _module_digest(model),
            _module_digest(predictor),
            tensor_digest([("R", R)]),
        )
        if before != after:
            raise ValueError("Frozen model/Phi/R changed during evaluation")
        return dict(
            scope=dict(
                partition="dev",
                originals=len(indices),
                test_used=False,
                fixed_TRAIN_readouts=True,
                R_refitted=False,
                model_or_predictor_updated=False,
                mask_is_predictor_input=False,
                source_and_candidate_action_only=True,
                spatial_forward="FP32; autocast disabled for frozen spatial evaluation",
                global_context_uncertainty=True,
                box_interpretation="Partial localization-box annotation; auxiliary, not the sole qualification criterion",
            ),
            actions=actions,
            squares=squares,
            query_sha256=dict(
                actions=actions["query_sha256"],
                **{g: value["query_sha256"] for g, value in squares.items()},
            ),
            bitwise_unchanged=True,
            model_predictor_R_sha256=list(after),
            seconds=time.perf_counter() - started,
        )
    finally:
        for module, mode in modes:
            module.training = mode
        torch.set_rng_state(rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state(cuda_rng, device)
