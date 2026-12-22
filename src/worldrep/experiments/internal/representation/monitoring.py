"""Epoch statistics and matched representation measurements."""

import math
import numpy as np


def finite(value):
    return (
        isinstance(value, (int, float))
        and (not isinstance(value, bool))
        and math.isfinite(value)
    )


def delta(before, after):
    """Compute risk reduction, preserving missing measurements as None."""
    return before - after if finite(before) and finite(after) else None


def interval_evidence(interval):
    if not isinstance(interval, dict):
        return "unknown"
    lo, hi = (interval.get("lower"), interval.get("upper"))
    if not finite(lo) or not finite(hi) or lo > hi:
        return "unknown"
    if lo > 0:
        return "positive_paired_evidence"
    if hi < 0:
        return "negative_paired_evidence"
    return "inconclusive_not_equivalence"


def paired_correct_interval(reference, candidate, *, seed=8041, repetitions=2000):
    """Bootstrap the paired accuracy difference in percentage points."""
    a, b = (reference.get("correct"), candidate.get("correct"))
    if (
        not isinstance(a, list)
        or not isinstance(b, list)
        or len(a) != len(b)
        or (len(a) < 2)
    ):
        return dict(
            evidence="unknown", reason="missing or unequal per-original correctness"
        )
    if any((type(v) is not bool for v in a + b)):
        return dict(evidence="unknown", reason="correctness must contain booleans")
    for key in ("train_original_sha256", "dev_original_sha256"):
        if not reference.get(key) or not candidate.get(key):
            return dict(
                evidence="unknown",
                reason="unverified original sequence: missing " + key,
            )
    for key in (
        "dev_originals",
        "train_originals",
        "train_original_sha256",
        "dev_original_sha256",
    ):
        if reference.get(key) != candidate.get(key):
            return dict(
                evidence="unknown", reason="unmatched classification protocol: " + key
            )
    if candidate.get("dev_originals", len(b)) != len(b):
        return dict(
            evidence="unknown", reason="declared DEV count does not match correctness"
        )
    values = (np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)) * 100
    generator = np.random.default_rng(seed)
    estimates = np.empty(repetitions)
    for start in range(0, repetitions, 100):
        size = min(100, repetitions - start)
        ids = generator.integers(0, len(values), size=(size, len(values)))
        estimates[start : start + size] = values[ids].mean(1)
    lower, upper = np.quantile(estimates, [0.025, 0.975])
    result = dict(
        mean=float(values.mean()),
        lower=float(lower),
        upper=float(upper),
        confidence=0.95,
        unit="accuracy_percentage_points",
        bootstrap_unit="original",
        repetitions=repetitions,
        originals=len(values),
        sequence_identity="explicit_ordered_original_hashes",
    )
    result["evidence"] = interval_evidence(result)
    return result


def _score(value):
    names = (
        "coordinate_feature_SSE",
        "R_feature_SSE",
        "feature_gain_percent",
        "feature_gain_CI95",
        "coordinate_RGB_MSE",
        "R_RGB_MSE",
        "RGB_gain_percent",
        "RGB_gain_CI95",
        "coordinate_box_MSE",
        "R_box_MSE",
        "box_gain_CI95",
        "observed_target_RGB_MSE",
        "observed_target_box_MSE",
        "feature_error_over_target_variance",
        "source_spectrum",
        "target_spectrum",
        "induced_RGB_prediction_change_MSE",
        "orthogonal_norm_lower_bound",
    )
    result = {key: value.get(key) for key in names}
    result["same_q_coordinate_feature_evidence"] = interval_evidence(
        value.get("feature_gain_CI95")
    )
    result["same_q_coordinate_RGB_evidence"] = interval_evidence(
        value.get("RGB_gain_CI95")
    )
    result["same_q_coordinate_box_evidence"] = interval_evidence(
        value.get("box_gain_CI95")
    )
    return result


def _risk_comparison(reference, candidate):
    """Compare independently fitted readouts at a training node."""
    return {
        "R_feature_SSE_reduction": delta(
            reference.get("R_feature_SSE"), candidate.get("R_feature_SSE")
        ),
        "R_RGB_MSE_reduction": delta(
            reference.get("R_RGB_MSE"), candidate.get("R_RGB_MSE")
        ),
        "R_box_MSE_reduction": delta(
            reference.get("R_box_MSE"), candidate.get("R_box_MSE")
        ),
        "normalized_feature_residual_reduction": delta(
            reference.get("feature_error_over_target_variance"),
            candidate.get("feature_error_over_target_variance"),
        ),
        "target_variance_change": delta(
            (candidate.get("target_spectrum") or {}).get("trace"),
            (reference.get("target_spectrum") or {}).get("trace"),
        ),
        "cross_node_uncertainty": "point_estimates_only; no cross_node paired risk CI stored",
    }


def _relations(node, initial, control, *, control_name="zero"):
    result = {}
    for group in ("primitives", "words", "unseen_mirror_starts"):
        result[group] = {}
        for name, row in node.get(group, {}).items():
            item = {}
            for readout in ("training_q", "fresh_TRAIN_q"):
                current = row.get(readout, {})
                item[readout] = _score(current)
                item[readout]["versus_initial"] = _risk_comparison(
                    initial.get(group, {}).get(name, {}).get(readout, {}), current
                )
                item[readout]["versus_matched_" + control_name] = _risk_comparison(
                    control.get(group, {}).get(name, {}).get(readout, {}), current
                )
            if group == "primitives":
                content = dict(row.get("content", {}))
                gain = content.get("content_gain_over_coordinate_percent")
                shuffled = content.get("shuffled_minus_matched_CI95")
                content["correct_vs_shuffled_evidence"] = interval_evidence(shuffled)
                content["coordinate_gain_interpretation"] = (
                    "positive_point_estimate"
                    if finite(gain) and gain > 0
                    else "nonpositive_point_estimate" if finite(gain) else "unknown"
                )
                for comparison, reference in (
                    ("initial", initial),
                    ("matched_" + control_name, control),
                ):
                    prior = reference.get(group, {}).get(name, {}).get("content", {})
                    content["risk_reduction_versus_" + comparison] = delta(
                        prior.get("content_feature_SSE"),
                        content.get("content_feature_SSE"),
                    )
                    content["gain_percentage_point_change_versus_" + comparison] = (
                        delta(gain, prior.get("content_gain_over_coordinate_percent"))
                    )
                content["cross_node_uncertainty"] = (
                    "point_estimates_only; matched/shuffled CI applies within this node"
                )
                item["content"] = content
                item["wrong_R"] = _score(row.get("wrong_R", {}))
                item["correct_R_over_wrong_R_RGB_reduction"] = delta(
                    row.get("wrong_R", {}).get("R_RGB_MSE"),
                    row.get("training_q", {}).get("R_RGB_MSE"),
                )
                item["outcome_interpretation"] = (
                    "geometry should preserve real RGB/occupancy; positive RGB gain over identity is not required"
                    if name in ("ROT", "MIRROR")
                    else "photometric changes require comparison with observed real endpoint"
                )
            result[group][name] = item
    result["compatibility"] = {}
    for name, row in node.get("compatibility", {}).items():
        value = dict(row)
        key = "discrepancy_over_target_spatial_variance"
        value["normalized_residual_reduction_vs_initial"] = delta(
            initial.get("compatibility", {}).get(name, {}).get(key), row.get(key)
        )
        value["normalized_residual_reduction_vs_" + control_name] = delta(
            control.get("compatibility", {}).get(name, {}).get(key), row.get(key)
        )
        value["interpretation"] = (
            "trend of data-weighted residual; nonzero alone is not failure"
        )
        result["compatibility"][name] = value
    return result


def summarize_matched_node(report, cfg, goal):
    """Summarize a node after matching its evaluation queries."""
    variants = report.get("variants", {})
    arms = tuple(cfg.get("train", {}).get("variants", ("joint", "zero")))
    nodes = {
        arm: variants.get(arm, {}).get("nodes", {}).get(str(goal), {}) for arm in arms
    }
    candidate_arm = "joint" if "joint" in arms else arms[0]
    initial = report.get("nodes", {}).get("adapted") or variants.get(
        candidate_arm, {}
    ).get("nodes", {}).get("0", {})
    updates_per_epoch = cfg.get("budget", {}).get("backbone_updates_per_epoch")
    result = dict(
        step=goal,
        epoch=(
            goal / updates_per_epoch
            if finite(updates_per_epoch) and updates_per_epoch > 0
            else None
        ),
        paired_nodes_complete=bool(nodes) and all(nodes.values()),
        candidate_arm=candidate_arm,
        zero={},
        relations={},
        limits=[
            "fixed small DEV probes; single seed; official TEST unused",
            "pointwise bootstrap intervals; repeated epoch/metric inspection has no multiple-comparison correction",
            "node-zero R is already fitted; positive absolute relation gain is not new posttraining contribution",
            "classification CI crossing zero does not establish equivalence or preservation",
            "effective rank and SIGReg alone do not establish semantic usefulness or absence of collapse",
            "feature error can fall by variance compression; inspect normalized residual and target variance together",
            "Representation-node summary; action and counterfactual queries are evaluated separately.",
        ],
    )
    if not result["paired_nodes_complete"]:
        result["evidence"] = "waiting_for_matched_evaluations"
        return result
    categories = {arm: value.get("frozen_category", {}) for arm, value in nodes.items()}
    for candidate, reference in (
        (candidate_arm, "zero"),
        ("joint", "anchor"),
        ("anchor", "zero"),
    ):
        if candidate in nodes and reference in nodes:
            result["zero"][
                candidate + "_minus_" + reference + "_classification_CI95"
            ] = paired_correct_interval(categories[reference], categories[candidate])
    for arm, node in nodes.items():
        category = categories[arm]
        result["zero"][arm] = dict(
            classification_accuracy=category.get("accuracy"),
            classification_scope=category.get("scope"),
            classification_vs_initial_CI95=paired_correct_interval(
                initial.get("frozen_category", {}), category
            ),
            spectra=node.get("spectra", {}),
            SIGReg_fixed_view=node.get("SIGReg_fixed_view"),
            SIGReg_change_vs_initial=delta(
                node.get("SIGReg_fixed_view"), initial.get("SIGReg_fixed_view")
            ),
        )
        result["zero"][arm]["spectra_change_vs_initial"] = {
            interface: {
                key: delta(
                    value.get(key),
                    initial.get("spectra", {}).get(interface, {}).get(key),
                )
                for key in ("trace", "effective_rank", "top1_variance_fraction")
            }
            for interface, value in node.get("spectra", {}).items()
        }
        control_name = (
            "zero"
            if "zero" in nodes
            else "anchor" if arm != "anchor" and "anchor" in nodes else "unavailable"
        )
        result["relations"][arm] = _relations(
            node, initial, nodes.get(control_name, {}), control_name=control_name
        )
    full_arm = "joint"
    if full_arm in nodes and "anchor" in nodes:
        result["fit1_ablation"] = dict(
            candidate=full_arm,
            reference="anchor",
            classification_CI95=paired_correct_interval(
                categories["anchor"], categories[full_arm]
            ),
            relations=_relations(
                nodes[full_arm], initial, nodes["anchor"], control_name="anchor"
            ),
            interpretation="Feature-matching ablation from a shared initialization and training budget; anchor removes fit1 and feature-based relation reseeding.",
        )
    result["evidence"] = (
        "matched_descriptive_and_paired_classification_evidence; inspect each primitive and both readouts"
        if len(arms) > 1
        else "single_arm_descriptive; no matched control yet"
    )
    return result


def _series_statistics(rows, key, previous=None):
    """Summarize finite measurements in chronological order."""
    previous = previous or {}
    samples = [row.get(key) for row in rows]
    values = np.asarray([value for value in samples if finite(value)], dtype=np.float64)
    invalid = sum(
        (
            isinstance(value, (float, int))
            and (not isinstance(value, bool))
            and (not finite(value))
            for value in samples
        )
    )
    missing = len(samples) - len(values) - invalid
    window = min(16, max(1, len(values) // 4)) if len(values) else 0
    mean = float(values.mean()) if len(values) else None
    first = float(values[:window].mean()) if window else None
    last = float(values[-window:].mean()) if window else None
    return dict(
        count=len(values),
        expected_count=len(rows),
        missing_count=missing,
        nonfinite_count=invalid,
        window_size=window,
        mean=mean,
        min=float(values.min()) if len(values) else None,
        max=float(values.max()) if len(values) else None,
        first_window_mean=first,
        last_window_mean=last,
        change_last_minus_first=delta(last, first),
        change_mean_vs_previous=delta(mean, previous.get("mean")),
        finite_status=(
            "nonfinite"
            if invalid
            else "unknown" if missing or not len(values) else "finite"
        ),
    )


def summarize_training_epoch(rows, cfg, goal, previous=None):
    """Summarize the recorded epoch ending at the selected update.

    Loss trends are final minus initial values."""
    per_epoch = cfg.get("budget", {}).get("backbone_updates_per_epoch")
    phases = ("J",)
    if (
        not isinstance(per_epoch, int)
        or isinstance(per_epoch, bool)
        or per_epoch < 1
        or per_epoch % 1
        or (not isinstance(goal, int))
        or isinstance(goal, bool)
        or (goal < 1)
        or goal % 1
    ):
        raise ValueError(
            "Epoch monitoring requires positive complete training cycles and goal"
        )
    start = max(0, goal - per_epoch)
    selected = sorted(
        (
            row
            for row in rows
            if isinstance(row.get("step"), int)
            and start < row["step"] <= goal
            and (row.get("phase") in phases)
        ),
        key=lambda row: row["step"],
    )

    def product(left, right):
        numeric = lambda value: isinstance(value, (int, float)) and (
            not isinstance(value, bool)
        )
        return left * right if numeric(left) and numeric(right) else None

    lamb = cfg.get("zero", {}).get("lamb")
    derived = []
    for row in selected:
        value = dict(row)
        value["fit0_contribution"] = product(
            1 - lamb if finite(lamb) else None, row.get("fit0")
        )
        value["nd0_contribution"] = product(lamb, row.get("nd0"))
        for key in ("fit1", "nd1"):
            value[key + "_contribution"] = (
                product(row.get(key + "_weight"), row.get(key))
                if row.get("first_terms_evaluated") is True
                else 0.0 if row.get("first_terms_evaluated") is False else None
            )
        derived.append(value)
    selected = derived
    prior = previous or {}
    expected = list(range(start + 1, goal + 1))
    mixed = len({row["variant"] for row in selected if row.get("variant")}) > 1
    complete = (
        [row["step"] for row in selected] == expected
        and (not mixed)
        and all((row["phase"] == "J" for row in selected))
    )
    objective_keys = ("zero", "fit0", "nd0", "fit1", "nd1", "core")
    contribution_keys = (
        "fit0_contribution",
        "nd0_contribution",
        "fit1_contribution",
        "nd1_contribution",
    )

    def objectives(values, before):
        return {
            key: _series_statistics(
                (
                    [row for row in values if row.get("first_terms_evaluated") is True]
                    if key in ("fit1", "nd1")
                    else values
                ),
                key,
                before.get(key),
            )
            for key in objective_keys
        }

    summary = dict(
        epoch=goal / per_epoch,
        goal=goal,
        interval=dict(start_exclusive=start, end_inclusive=goal),
        selected_update_count=len(selected),
        expected_update_count=len(expected),
        complete_epoch_log=complete,
        mixed_variants=mixed,
        training_mode="joint",
        backbone_updates_per_batch=1,
        evaluated_first_order_update_count=sum(
            (row.get("first_terms_evaluated") is True for row in selected)
        ),
        objectives=objectives(selected, prior.get("objectives", {})),
        phases={},
        contributions={
            key: _series_statistics(
                selected, key, prior.get("contributions", {}).get(key)
            )
            for key in contribution_keys
        },
        schedule={},
        gradients={},
        timing={},
        interpretation=[
            "loss changes are current minus reference; negative means decrease, not proof of relation usefulness",
            "fit1/nd1 exclude unevaluated placeholder zeros; zero control has no first-order loss measurement",
            "anchor evaluates raw fit1 as a diagnostic but its fit1 contribution and optimization weight are zero",
            "joint core uses fixed calibrated first-order weights; raw losses and their weighted contributions remain distinct",
            "fit1_weight/nd1_weight are effective weights already including first_order_coefficient; contributions multiply raw loss by logged weight once",
            "raw unevaluated fit1/nd1 are unknown, while their actual objective contributions are exactly zero on non-first-order steps",
            "window size is min(16, max(1, observed_count // 4)); first/last windows use finite chronological observations",
            "finite statistics exclude nonfinite/missing values but expose their counts; missing measurements never certify correctness",
        ],
    )
    for phase in phases:
        phase_rows = [row for row in selected if row["phase"] == phase]
        phase_prior = prior.get("phases", {}).get(phase, {})
        summary["phases"][phase] = dict(
            updates=len(phase_rows),
            objectives=objectives(phase_rows, phase_prior.get("objectives", {})),
            contributions={
                key: _series_statistics(
                    phase_rows, key, phase_prior.get("contributions", {}).get(key)
                )
                for key in contribution_keys
            },
        )
    for key in (
        "lr",
        "q_lr",
        "ramp",
        "first_order_coefficient",
        "fit1_weight",
        "nd1_weight",
    ):
        summary["schedule"][key] = _series_statistics(
            selected, key, prior.get("schedule", {}).get(key)
        )
    for key in (
        "encoder_zero_gradient_norm",
        "encoder_weighted_first_gradient_norm",
        "encoder_first_to_zero_gradient_ratio",
        "encoder_zero_first_gradient_cosine",
        "model_gradient_norm_before_clip",
        "q_gradient_norm_before_clip",
    ):
        audited = [row for row in selected if row.get(key) is not None]
        summary["gradients"][key] = _series_statistics(
            audited, key, prior.get("gradients", {}).get(key)
        )
        summary["gradients"][key]["last_audited_step"] = (
            audited[-1]["step"] if audited else None
        )
    batch_rows = [row for row in selected if row["phase"] == "J"]
    batch_size = cfg.get("train", {}).get("batch_size")
    original_counts = [
        row.get(
            "distinct_originals_in_batch",
            row.get("distinct_originals_in_pair", batch_size),
        )
        for row in batch_rows
    ]
    first_counts = [
        (
            row.get("first_order_examples_evaluated")
            if row.get("first_terms_evaluated") is True
            else 0
        )
        for row in batch_rows
    ]
    summary["processed_originals_in_pairs"] = (
        sum(original_counts)
        if batch_rows and all((finite(value) for value in original_counts))
        else None
    )
    summary["processed_originals_in_batches"] = summary["processed_originals_in_pairs"]
    summary["first_order_examples_evaluated"] = (
        sum(first_counts)
        if batch_rows and all((finite(value) for value in first_counts))
        else None
    )
    summary["sample_count_scope"] = (
        "Each original batch contributes one encoder update; relation calibration and evaluation are recorded separately."
    )
    timing = summary["timing"]
    timing["pairs"] = len(batch_rows)
    timing["batches"] = len(batch_rows)
    timing["backbone_updates_per_batch"] = 1
    for name, key in (
        ("training_pair_seconds", "seconds_per_pair"),
        ("data_wait_seconds", "data_wait_seconds"),
        ("R_update_seconds", "R_update_seconds_on_pair"),
        ("evaluation_seconds", "evaluation_seconds_on_pair"),
    ):
        measured_rows = (
            [
                dict(row, **{key: row.get("seconds_per_batch", row.get(key))})
                for row in batch_rows
            ]
            if name == "training_pair_seconds"
            else batch_rows
        )
        stats = _series_statistics(
            measured_rows, key, prior.get("timing", {}).get(name)
        )
        stats["sum"] = (
            sum((row[key] for row in measured_rows))
            if batch_rows and stats["finite_status"] == "finite"
            else None
        )
        timing[name] = stats
    timing["training_batch_seconds"] = dict(timing["training_pair_seconds"])
    components = [
        timing[key]["sum"]
        for key in (
            "training_pair_seconds",
            "data_wait_seconds",
            "R_update_seconds",
            "evaluation_seconds",
        )
    ]
    timing["measured_component_subtotal_seconds"] = (
        sum(components) if all((finite(value) for value in components)) else None
    )
    timing["interpretation"] = (
        "count J rows once per batch: "
        + "training duration excludes separately recorded loader wait, R and evaluation; subtotal adds those components once. It is not full wall time: preparation, checkpoint IO, between-arm setup and unrecorded external waiting are excluded; recorded host timings can include resource contention"
    )
    required = [summary["objectives"][key] for key in ("zero", "fit0", "nd0", "core")]
    first_rows = [row for row in selected if row.get("first_terms_evaluated") is True]
    if first_rows:
        required.extend((summary["objectives"][key] for key in ("fit1", "nd1")))
    required.extend(summary["schedule"].values())
    required.extend(summary["contributions"].values())
    measured = (
        required
        + list(summary["gradients"].values())
        + [
            timing[key]
            for key in (
                "training_pair_seconds",
                "data_wait_seconds",
                "R_update_seconds",
                "evaluation_seconds",
            )
        ]
    )
    summary["finite_status"] = (
        "nonfinite"
        if any((item["nonfinite_count"] for item in measured))
        else (
            "unknown"
            if not complete
            or any((item["finite_status"] != "finite" for item in required))
            else "finite"
        )
    )
    return summary
