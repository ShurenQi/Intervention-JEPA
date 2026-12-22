"""Reporting builders for within-representation visual-world results (Section 3.1).

Produces English IEEEtran LaTeX tables, Markdown summaries, and structured JSON for:
  - Table 2: Primitive ablation across Passive JEPA, Fit Only, Anchor Only, and Intervention JEPA
  - Table 3: Zero-shot compositionality on unseen geometric (e_geo) and photometric (e_pho) paths
  - Table 5: Counterfactual prediction with frozen-base action predictors
  - Table 6: Active counterfactual decision making (Succ and e_task)
  - Fig. 6:  Finite-sample operator learnability (excess risk e_risk(n) and operator error e_op(n))
"""

import gzip
import json
from pathlib import Path

from worldrep.common.io import write_json

PRIMITIVES = ("ROT", "MIRROR", "BRIGHTNESS", "CONTRAST")
GEOMETRIC_WORDS = ("ROT_2", "ROT_3", "ROT_MIRROR", "MIRROR_ROT", "MIRROR_ROT_MIRROR")
PHOTOMETRIC_WORDS = (
    "BRIGHTNESS_2",
    "CONTRAST_2",
    "BRIGHTNESS_CONTRAST",
    "CONTRAST_BRIGHTNESS",
    "ROT_BRIGHTNESS",
    "MIRROR_BRIGHTNESS",
    "BRIGHTNESS_MIRROR",
    "MIRROR_CONTRAST",
)
DECISION_COMPOSITES = (
    "ROT_2",
    "ROT_3",
    "ROT_MIRROR",
    "MIRROR_ROT",
    "BRIGHTNESS_CONTRAST",
    "CONTRAST_BRIGHTNESS",
    "ROT_BRIGHTNESS",
    "MIRROR_CONTRAST",
)
VARIANCE_REFERENCES = {
    "ROT_2": ("180", "source_spectrum"),
    "ROT_3": ("270", "source_spectrum"),
    "ROT_MIRROR": ("90", "target_spectrum"),
    "MIRROR_ROT": ("270", "target_spectrum"),
    "MIRROR_ROT_MIRROR": ("270", "source_spectrum"),
}
QUERY_LABELS = {
    "ROT": "Rot90",
    "MIRROR": "Mirror",
    "BRIGHTNESS": "Brightness",
    "CONTRAST": "Contrast",
    "ROT_2": "Rot180",
    "ROT_3": "Rot270",
    "ROT_MIRROR": "Rot90 + Mirror",
    "MIRROR_ROT": "Mirror + Rot90",
    "MIRROR_ROT_MIRROR": "Mirror + Rot90 + Mirror",
    "BRIGHTNESS_2": "Brightness x2",
    "CONTRAST_2": "Contrast x2",
    "BRIGHTNESS_CONTRAST": "Brightness + Contrast",
    "CONTRAST_BRIGHTNESS": "Contrast + Brightness",
    "ROT_BRIGHTNESS": "Rot90 + Brightness",
    "MIRROR_BRIGHTNESS": "Mirror + Brightness",
    "BRIGHTNESS_MIRROR": "Brightness + Mirror",
    "MIRROR_CONTRAST": "Mirror + Contrast",
}


def _read_payload(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else (Path(root) / path).resolve()


def _reduction(baseline, proposed):
    return 100.0 * (1.0 - proposed / baseline) if baseline else 0.0


def _improvement(baseline, proposed):
    return 100.0 * (proposed / baseline - 1.0) if baseline else 0.0


def _load_nodes(root, spec):
    """Load shared-step evaluation nodes for representation arms."""
    arms = spec.get("representations", {})
    reports = {name: _read_payload(_resolve(root, path)) for name, path in arms.items()}
    if not reports:
        return {}
    step = spec.get("evaluation_step")
    if step is None:
        common = set.intersection(
            *(
                set(map(int, variant["nodes"]))
                for report in reports.values()
                for variant in report["variants"].values()
            )
        )
        if not common:
            raise ValueError("Representation arms have no shared evaluation step")
        step = max(common)
    return {
        arm: report["variants"][arm]["nodes"][str(step)]
        for report in reports.values()
        for arm in report["variants"]
    }


def _markdown_table(title, headers, rows):
    lines = [
        f"### {title}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _latex_table(caption, label, colspec, headers, rows):
    body = "\n".join("        " + " & ".join(row) + r" \\" for row in rows)
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"    \centering",
            f"    \\caption{{{caption}}}",
            f"    \\label{{{label}}}",
            r"    \footnotesize",
            f"    \\begin{{tabular}}{{{colspec}}}",
            r"        \toprule",
            "        " + " & ".join(headers) + r" \\",
            r"        \midrule",
            body,
            r"        \bottomrule",
            r"    \end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def build_table2_ablation(nodes):
    """Table 2: Single-step connection learning & objective synergy (e_geo and e_pho)."""
    arm_order = [
        ("zero", "JEPA (L^(0))"),
        ("fitonly", "Fit Only"),
        ("anchor", "Anchor Only"),
        ("joint", "Intervention JEPA"),
    ]
    available = [(k, name) for k, name in arm_order if k in nodes]
    if not available:
        return None
    shift_source = "joint" if "joint" in nodes else available[0][0]
    data_rows = []
    for prim in PRIMITIVES:
        is_pho = prim in PRIMITIVES[2:]
        metric_name = "e_pho (1e-3)" if is_pho else "e_geo"
        ref_m = nodes[shift_source]["primitives"][prim]["fresh_TRAIN_q"]
        shift_val = (
            ref_m["coordinate_RGB_MSE"] * 1000.0
            if is_pho
            else ref_m["coordinate_feature_SSE"] / ref_m["target_spectrum"]["trace"]
        )
        values = {}
        for key, _ in available:
            m = nodes[key]["primitives"][prim]["fresh_TRAIN_q"]
            values[key] = (
                m["R_RGB_MSE"] * 1000.0
                if is_pho
                else m["R_feature_SSE"] / m["target_spectrum"]["trace"]
            )
        ours_val = values.get("joint")
        zero_val = values.get("zero")
        data_rows.append(
            dict(
                primitive=prim,
                label=QUERY_LABELS[prim],
                metric=metric_name,
                spatial_shift=shift_val,
                values=values,
                delta_vs_shift_pct=(
                    _reduction(shift_val, ours_val) if ours_val is not None else None
                ),
                delta_vs_jepa_pct=(
                    _reduction(zero_val, ours_val)
                    if (ours_val is not None and zero_val is not None)
                    else None
                ),
            )
        )
    headers = [
        "Intervention",
        "Metric",
        "Spatial Shift (U S_g)",
        *[name for _, name in available],
        "Delta vs. Shift",
        "Delta vs. JEPA",
    ]
    str_rows = [
        [
            r["label"],
            r["metric"],
            f"{r['spatial_shift']:.2f}",
            *[f"{r['values'][k]:.2f}" for k, _ in available],
            f"-{r['delta_vs_shift_pct']:.2f}%" if r["delta_vs_shift_pct"] is not None else "--",
            f"-{r['delta_vs_jepa_pct']:.2f}%" if r["delta_vs_jepa_pct"] is not None else "--",
        ]
        for r in data_rows
    ]
    return dict(
        id="table-2",
        label="tab:report-primitives",
        caption="Single-Step Connection Learning: Shared Orthogonal Transport and Objective Synergy",
        rows=data_rows,
        markdown=_markdown_table(
            "Table 2: Single-Step Connection Learning and Objective Synergy",
            headers,
            str_rows,
        ),
        latex=_latex_table(
            "Single-Step Connection Learning: Shared Orthogonal Transport and Objective Synergy",
            "tab:report-primitives",
            "@{}ll" + "c" * (len(available) + 3) + "@{}",
            headers,
            str_rows,
        ),
    )


def build_table3_composition(nodes):
    """Table 3: Zero-shot compositionality under Intervention JEPA (e_geo and e_pho)."""
    if "joint" not in nodes:
        return None
    joint = nodes["joint"]
    data_rows = []
    for word in GEOMETRIC_WORDS:
        m = joint["words"][word]["fresh_TRAIN_q"]
        angle, spectrum = VARIANCE_REFERENCES[word]
        var = joint["unseen_mirror_starts"][angle]["fresh_TRAIN_q"][spectrum]["trace"]
        coord = m["coordinate_feature_SSE"] / var
        ours = m["R_feature_SSE"] / var
        data_rows.append(
            dict(
                query=word,
                label=QUERY_LABELS[word],
                metric="e_geo",
                coordinate=coord,
                intervention_jepa=ours,
                reduction_pct=_reduction(coord, ours),
            )
        )
    for word in PHOTOMETRIC_WORDS:
        m = joint["words"][word]["fresh_TRAIN_q"]
        coord = m["coordinate_RGB_MSE"] * 1000.0
        ours = m["R_RGB_MSE"] * 1000.0
        data_rows.append(
            dict(
                query=word,
                label=QUERY_LABELS[word],
                metric="e_pho (1e-3)",
                coordinate=coord,
                intervention_jepa=ours,
                reduction_pct=_reduction(coord, ours),
            )
        )
    headers = ["Unseen Path", "Metric", "Coordinate (U S_w)", "Intervention JEPA", "Delta (%)"]
    str_rows = [
        [
            r["label"],
            r["metric"],
            f"{r['coordinate']:.2f}",
            f"{r['intervention_jepa']:.2f}",
            f"-{r['reduction_pct']:.1f}%",
        ]
        for r in data_rows
    ]
    return dict(
        id="table-3",
        label="tab:report-composition",
        caption="Zero-Shot Compositionality Across Unseen Multi-Step Pathways",
        rows=data_rows,
        markdown=_markdown_table(
            "Table 3: Zero-Shot Compositionality", headers, str_rows
        ),
        latex=_latex_table(
            "Zero-Shot Compositionality Across Unseen Multi-Step Pathways",
            "tab:report-composition",
            "@{}llccc@{}",
            headers,
            str_rows,
        ),
    )


def build_table5_counterfactual(root, spec):
    """Table 5: Counterfactual prediction on frozen representation + action predictor."""
    actions = spec.get("actions", {})
    if "joint" not in actions or "initial" not in actions:
        return None
    joint_eval = _read_payload(_resolve(root, actions["joint"]))["evaluation"]
    init_eval = _read_payload(_resolve(root, actions["initial"]))["evaluation"]
    data_rows = []
    for prim in PRIMITIVES:
        is_pho = prim in PRIMITIVES[2:]
        sq_j = joint_eval["squares"][prim]
        sq_0 = init_eval["squares"][prim]
        for path_key, path_label in (("lhs", "g -> a"), ("rhs", "a -> g")):
            if is_pho:
                pj = sq_j["readouts"]["balanced_TRAIN_q"]["paths"]
                p0 = sq_0["readouts"]["balanced_TRAIN_q"]["paths"]
                coord = pj["coordinate_" + path_key]["RGB_MSE"] * 1000.0
                init_v = p0[path_key]["RGB_MSE"] * 1000.0
                ours = pj[path_key]["RGB_MSE"] * 1000.0
            else:
                pj = sq_j["feature_paths"]
                p0 = sq_0["feature_paths"]
                coord = pj["coordinate_" + path_key]["normalized_feature_SSE"]
                init_v = p0[path_key]["normalized_feature_SSE"]
                ours = pj[path_key]["normalized_feature_SSE"]
            data_rows.append(
                dict(
                    primitive=prim,
                    label=QUERY_LABELS[prim],
                    pathway=path_label,
                    metric="e_pho (1e-3)" if is_pho else "e_geo",
                    coordinate=coord,
                    initial_phi=init_v,
                    intervention_jepa=ours,
                    reduction_vs_coord_pct=_reduction(coord, ours),
                )
            )
    headers = ["Intervention", "Path", "Metric", "I_d + Phi", "R_g + Init Phi", "Intervention JEPA", "Delta (%)"]
    str_rows = [
        [
            r["label"],
            r["pathway"],
            r["metric"],
            f"{r['coordinate']:.2f}",
            f"{r['initial_phi']:.2f}",
            f"{r['intervention_jepa']:.2f}",
            f"-{r['reduction_vs_coord_pct']:.1f}%",
        ]
        for r in data_rows
    ]
    return dict(
        id="table-5",
        label="tab:report-counterfactual-square",
        caption="Counterfactual Prediction Across Geometric and Photometric Pathways",
        rows=data_rows,
        markdown=_markdown_table(
            "Table 5: Counterfactual Prediction", headers, str_rows
        ),
        latex=_latex_table(
            "Counterfactual Prediction Across Geometric and Photometric Pathways",
            "tab:report-counterfactual-square",
            "@{}lllcccc@{}",
            headers,
            str_rows,
        ),
    )


def build_table6_decisions(root, spec):
    """Table 6: Active counterfactual action selection (Succ and e_task)."""
    dec = spec.get("decisions", {})
    if not dec:
        return None
    data_rows = []
    for section, queries in (("single", PRIMITIVES), ("composite", DECISION_COMPOSITES)):
        dirs = dec.get(section)
        if not dirs or "zero" not in dirs or "joint" not in dirs:
            continue
        zero_dir = _resolve(root, dirs["zero"])
        joint_dir = _resolve(root, dirs["joint"])
        for query in queries:
            zf = zero_dir / f"query-{query}.json"
            jf = joint_dir / f"query-{query}.json"
            if not (zf.is_file() and jf.is_file()):
                continue
            zr, jr = _read_payload(zf), _read_payload(jf)
            zs = zr["methods"]["connection_lhs"]["success"]["mean"] * 100.0
            js = jr["methods"]["connection_lhs"]["success"]["mean"] * 100.0
            ze = zr["methods"]["connection_lhs"]["risk"]["mean"] * 100000.0
            je = jr["methods"]["connection_lhs"]["risk"]["mean"] * 100000.0
            data_rows.append(
                dict(
                    group=section,
                    query=query,
                    label=QUERY_LABELS[query],
                    passive_succ_pct=zs,
                    ours_succ_pct=js,
                    passive_etask_1e5=ze,
                    ours_etask_1e5=je,
                    etask_reduction_pct=_reduction(ze, je),
                )
            )
    if not data_rows:
        return None
    headers = [
        "Pathway",
        "Passive Succ (%)",
        "Ours Succ (%)",
        "Passive e_task (1e-5)",
        "Ours e_task (1e-5)",
        "e_task Delta (%)",
    ]
    str_rows = [
        [
            r["label"],
            f"{r['passive_succ_pct']:.2f}",
            f"{r['ours_succ_pct']:.2f}",
            f"{r['passive_etask_1e5']:.2f}",
            f"{r['ours_etask_1e5']:.2f}",
            f"-{r['etask_reduction_pct']:.1f}%",
        ]
        for r in data_rows
    ]
    return dict(
        id="table-6",
        label="tab:report-counterfactual-decisions",
        caption="Active Counterfactual Action Selection (Pre-Execution Planning)",
        rows=data_rows,
        markdown=_markdown_table(
            "Table 6: Active Counterfactual Action Selection", headers, str_rows
        ),
        latex=_latex_table(
            "Active Counterfactual Action Selection (Pre-Execution Planning)",
            "tab:report-counterfactual-decisions",
            "@{}lccccc@{}",
            headers,
            str_rows,
        ),
    )


def build_fig6_estimation(root, spec):
    """Fig. 6: Finite-sample operator learnability (e_risk(n) and e_op(n), Prop. 4)."""
    est_path = spec.get("estimation")
    if not est_path:
        return None
    summary = _read_payload(_resolve(root, est_path))
    bases = summary.get("bases", {summary.get("base", "joint"): summary})
    curves = {}
    for base, payload in bases.items():
        curves[base] = {}
        for prim, rows in payload.get("curves", {}).items():
            curves[base][prim] = [
                dict(
                    n=row["originals"],
                    e_risk_mean=row.get("e_risk_mean", row["mean"]),
                    e_risk_p10_p90=row.get(
                        "e_risk_p10_p90", row["repeated_subset_p10_p90"]
                    ),
                    e_op_mean=row.get("e_op_mean", row["action_variability_mean"]),
                    e_op_p10_p90=row.get("e_op_p10_p90"),
                )
                for row in rows
            ]
    return dict(
        id="fig-6",
        label="fig:report-estimation",
        title="Statistical Learnability of Shared Orthogonal Connections (Proposition 4)",
        curves=curves,
    )


def build(root, spec, output):
    """Build all available core internal tables (Tables 2, 3, 5, 6) and Fig. 6 data."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    nodes = _load_nodes(root, spec)
    artifacts = {}
    for builder in (
        lambda: build_table2_ablation(nodes),
        lambda: build_table3_composition(nodes),
        lambda: build_table5_counterfactual(root, spec),
        lambda: build_table6_decisions(root, spec),
    ):
        item = builder()
        if item is None:
            continue
        name = item["id"]
        (output / f"{name}.tex").write_text(item["latex"], encoding="utf-8")
        (output / f"{name}.md").write_text(item["markdown"], encoding="utf-8")
        write_json(output / f"{name}.json", {k: v for k, v in item.items() if k not in ("latex", "markdown")})
        artifacts[name] = dict(tex=f"{name}.tex", md=f"{name}.md", rows=len(item["rows"]))

    fig6 = build_fig6_estimation(root, spec)
    if fig6 is not None:
        write_json(output / "fig-6-estimation.json", fig6)
        artifacts["fig-6"] = dict(json="fig-6-estimation.json", bases=sorted(fig6["curves"]))
    return artifacts
