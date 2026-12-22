"""Reporting builders for cross-representation Platonic consistency results (Section 3.2).

Produces English IEEEtran LaTeX tables (with \\cite), Markdown summaries, and JSON for:
  - Table 7: Unpaired Platonic consistency on COCO and zero-shot visual classification
  - Table 8: Zero-shot retrieval and caption generation transfer on Flickr30k
  - Table 9: Generalization beyond intervened words & categories on filtered Flickr30k splits
  - Fig. 13: Unpaired alignment stability across independent solver runs (min/Q25/mean/Q75/max)
"""

import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from worldrep.common.io import write_json

CITATIONS = {
    "Procrustes": "schoenemann1966procrustes",
    "CLIP B/32": "radford2021clip",
    "MPNet": "song2020mpnet",
    "Next-token BERT (33M)": "balestriero2026platonic",
    "Next-token BERT (109M)": "balestriero2026platonic",
    "Qwen3-8B (Emb.)": "zhang2025qwen3embedding",
    "Qwen3-8B": "qwen2025qwen3",
}

JEPA_ARMS = (
    ("frozen", r"Pretrained $\mathcal{L}^{(0)}$~\cite{balestriero2026platonic}", "Pretrained L^(0)"),
    ("zero", r"Post-trained $\mathcal{L}^{(0)}$~\cite{balestriero2026platonic}", "Post-trained L^(0)"),
    ("first", r"\textbf{Intervention JEPA} ($\mathcal{L}^{(0)}+\Lfitone+\Lndone$)", "Intervention JEPA"),
)

OOD_GROUPS = (
    ("full", "All Test"),
    ("without_red_or_blue_mentions", 'No "Red" / "Blue"'),
    ("without_trained_category_mentions", "No Trained Categories"),
)


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else (Path(root) / path).resolve()


def _stats(values, scale=1.0):
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64) * scale
    return dict(
        mean=float(mean(arr.tolist())),
        sd=(float(stdev(arr.tolist())) if len(arr) > 1 else None),
        min=float(arr.min()),
        q25=float(np.quantile(arr, 0.25)),
        q75=float(np.quantile(arr, 0.75)),
        max=float(arr.max()),
        runs=int(len(arr)),
    )


def _fmt_md(stat):
    if stat is None:
        return "--"
    if stat.get("range"):
        lo, hi = stat["range"]
        return f"{lo:.2f}--{hi:.2f}"
    if stat.get("sd") is None:
        return f"{stat['mean']:.2f}"
    return f"{stat['mean']:.2f} +/- {stat['sd']:.2f}"


def _fmt_tex(stat, *, italic=False, bold=False):
    if stat is None:
        return r"\textemdash"
    if stat.get("range"):
        lo, hi = stat["range"]
        text = f"{lo:.2f}--{hi:.2f}"
    else:
        val = f"{stat['mean']:.2f}"
        if bold:
            val = rf"\textbf{{{val}}}"
        text = (
            val
            if stat.get("sd") is None
            else rf"\prhstat{{{val}}}{{{stat['sd']:.2f}}}"
        )
    return rf"\textit{{{text}}}" if italic else text


def _collect_coco_entry(root, paths):
    """Aggregate one or more score-coco summary.json files across seeds."""
    keys = ("foscttm", "CIFAR-10", "CIFAR-100", "ImageNet-100")
    scales = {"foscttm": 1e4, "CIFAR-10": 100.0, "CIFAR-100": 100.0, "ImageNet-100": 100.0}
    buckets = {k: [] for k in keys}
    for path in paths:
        payload = _read_json(_resolve(root, path))
        for run in payload.get("runs", []):
            for k in keys:
                if k in run.get("metrics", {}):
                    buckets[k].append(run["metrics"][k])
    return {k: _stats(buckets[k], scales[k]) for k in keys}


def _collect_flickr_entry(root, paths, group="full"):
    """Aggregate one or more score-flickr summary.json files for a given split."""
    buckets = {"foscttm": [], "r1": []}
    for path in paths:
        payload = _read_json(_resolve(root, path))
        for run in payload.get("runs", []):
            scores = run.get("scores", {}).get(group, {})
            if scores.get("foscttm") is not None:
                buckets["foscttm"].append(scores["foscttm"])
            if scores.get("r1") is not None:
                buckets["r1"].append(scores["r1"])
    return {
        "foscttm": _stats(buckets["foscttm"], 1e4),
        "r1": _stats(buckets["r1"], 100.0),
    }


def _collect_caption_entry(root, paths):
    """Aggregate one or more caption-evaluate summary.json files."""
    buckets = {"CIDEr": [], "BLEU-4": []}
    for path in paths:
        payload = _read_json(_resolve(root, path))
        runs = payload.get("runs") or [payload]
        for run in runs:
            metrics = run.get("metrics", run)
            if "CIDEr" in metrics:
                buckets["CIDEr"].append(metrics["CIDEr"])
            if "BLEU-4" in metrics:
                buckets["BLEU-4"].append(metrics["BLEU-4"])
    return {
        "CIDEr": _stats(buckets["CIDEr"], 1e3),
        "BLEU-4": _stats(buckets["BLEU-4"], 1e3),
    }


def _render_md_table(title, headers, rows):
    lines = [
        f"### {title}",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def _render_ieee_table(caption, label, colspec, headers, body_lines):
    return "\n".join(
        [
            r"\begin{table*}[t]",
            r"    \centering",
            f"    \\caption{{{caption}}}",
            f"    \\label{{{label}}}",
            r"    \footnotesize",
            f"    \\begin{{tabularx}}{{\\textwidth}}{{{colspec}}}",
            r"        \toprule",
            "        " + " & ".join(headers) + r" \\",
            r"        \midrule",
            *("        " + line for line in body_lines),
            r"        \bottomrule",
            r"    \end{tabularx}",
            r"\end{table*}",
            "",
        ]
    )


def _load_table7_references(root, spec):
    """Load cited Table 7 baselines from configs/data/references.json when provided."""
    ref_path = spec.get("references")
    if not ref_path:
        return {}
    payload = _read_json(_resolve(root, ref_path))
    scales = {"foscttm": 1e4, "CIFAR-10": 100.0, "CIFAR-100": 100.0, "ImageNet-100": 100.0}
    out = {}
    for row in payload.get("references", []):
        if row.get("table") != 7:
            continue
        is_raw = row.get("units", "raw") == "raw"
        stats = {}
        for k, val in row.get("metrics", {}).items():
            if "range" in val:
                stats[k] = {"range": val["range"]}
            else:
                factor = scales.get(k, 1.0) if is_raw else 1.0
                stats[k] = {
                    "mean": float(val["mean"]) * factor,
                    "sd": (
                        float(val["sample_sd"]) * factor
                        if val.get("sample_sd") is not None
                        else None
                    ),
                }
        out[row["arm"]] = {"stats": stats}
    return out


def build_table7_coco(root, spec):
    """Table 7: Unpaired Platonic consistency on COCO and zero-shot classification."""
    entries = dict(_load_table7_references(root, spec))
    entries.update(spec.get("coco", {}))
    if not entries:
        return None
    metrics = ("foscttm", "CIFAR-10", "CIFAR-100", "ImageNet-100")
    headers = [
        "Method",
        "COCO FOSCTTM (1e-4) v",
        "CIFAR-10 Top-1 (%) ^",
        "CIFAR-100 Top-5 (%) ^",
        "ImageNet-100 Top-5 (%) ^",
    ]
    tex_headers = [
        "Method",
        r"COCO FOSCTTM ($10^{-4}$) $\downarrow$",
        r"CIFAR-10 Top-1 $\uparrow$",
        r"CIFAR-100 Top-5 $\uparrow$",
        r"ImageNet-100 Top-5 $\uparrow$",
    ]
    md_rows, tex_lines, summary = [], [], {}

    def add_group(title, items, *, ref=False):
        tex_lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for key, label_tex, label_md in items:
            if key not in entries:
                continue
            item = entries[key]
            stats = (
                item["stats"]
                if isinstance(item, dict) and "stats" in item
                else _collect_coco_entry(root, item if isinstance(item, list) else [item])
            )
            summary[key] = stats
            md_rows.append([label_md, *(_fmt_md(stats.get(m)) for m in metrics)])
            tex_lines.append(
                label_tex
                + " & "
                + " & ".join(_fmt_tex(stats.get(m), italic=ref) for m in metrics)
                + r" \\"
            )

    add_group(
        "Upper-bound references",
        [
            ("Procrustes", r"\textit{Procrustes}~\cite{schoenemann1966procrustes}", "*Procrustes*"),
            ("CLIP B/32", r"\textit{CLIP B/32}~\cite{radford2021clip}", "*CLIP B/32*"),
        ],
        ref=True,
    )
    tex_lines.append(r"\midrule")
    add_group(
        "Mainstream language models",
        [
            (name, rf"{name}~\cite{{{CITATIONS[name]}}}", name)
            for name in ("MPNet", "Next-token BERT (33M)", "Next-token BERT (109M)", "Qwen3-8B (Emb.)", "Qwen3-8B")
        ],
    )
    for scale in (33, 109):
        scale_items = [
            (f"{scale}M:{arm}", tex_lbl, f"{scale}M {md_lbl}")
            for arm, tex_lbl, md_lbl in JEPA_ARMS
            if f"{scale}M:{arm}" in entries
        ]
        if scale_items:
            tex_lines.append(r"\midrule")
            add_group(f"JEPA family ({scale}M)", scale_items)

    return dict(
        id="table-7",
        label="tab:report-platonic-unpaired",
        caption="Unpaired Platonic Consistency on COCO and Zero-Shot Visual Classification",
        summary=summary,
        markdown=_render_md_table(
            "Table 7: Unpaired Platonic Consistency on COCO and Zero-Shot Classification",
            headers,
            md_rows,
        ),
        latex=_render_ieee_table(
            "Unpaired Platonic Consistency on COCO and Zero-Shot Visual Classification",
            "tab:report-platonic-unpaired",
            "@{}Xcccc@{}",
            tex_headers,
            tex_lines,
        ),
    )


def build_table8_flickr(root, spec):
    """Table 8: Flickr30k consistency, zero-shot retrieval, and caption generation."""
    flickr = spec.get("flickr", {})
    caption = spec.get("caption", {})
    if not flickr and not caption:
        return None
    headers = [
        "Method",
        "FOSCTTM (1e-4) v",
        "R@1 (%) ^",
        "CIDEr (1e-3) ^",
        "BLEU-4 (1e-3) ^",
    ]
    tex_headers = [
        "Method",
        r"FOSCTTM ($10^{-4}$) $\downarrow$",
        r"R@1 (\%) $\uparrow$",
        r"CIDEr ($10^{-3}$) $\uparrow$",
        r"BLEU-4 ($10^{-3}$) $\uparrow$",
    ]
    md_rows, tex_lines, summary = [], [], {}

    def add_group(title, items, *, ref=False):
        tex_lines.append(rf"\multicolumn{{5}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for key, label_tex, label_md in items:
            if key not in flickr and key not in caption:
                continue
            f_stats = (
                _collect_flickr_entry(root, flickr[key] if isinstance(flickr[key], list) else [flickr[key]])
                if key in flickr
                else {"foscttm": None, "r1": None}
            )
            c_stats = (
                _collect_caption_entry(root, caption[key] if isinstance(caption[key], list) else [caption[key]])
                if key in caption
                else {"CIDEr": None, "BLEU-4": None}
            )
            combined = {**f_stats, **c_stats}
            summary[key] = combined
            cols = ("foscttm", "r1", "CIDEr", "BLEU-4")
            md_rows.append([label_md, *(_fmt_md(combined.get(c)) for c in cols)])
            tex_lines.append(
                label_tex
                + " & "
                + " & ".join(_fmt_tex(combined.get(c), italic=ref) for c in cols)
                + r" \\"
            )

    add_group(
        "Upper-bound references",
        [
            ("Procrustes", r"\textit{Procrustes}~\cite{schoenemann1966procrustes}", "*Procrustes*"),
            ("CLIP B/32", r"\textit{CLIP B/32}~\cite{radford2021clip}", "*CLIP B/32*"),
        ],
        ref=True,
    )
    tex_lines.append(r"\midrule")
    add_group(
        "Mainstream language models",
        [
            (name, rf"{name}~\cite{{{CITATIONS[name]}}}", name)
            for name in ("MPNet", "Next-token BERT (33M)", "Qwen3-8B (Emb.)", "Qwen3-8B")
        ],
    )
    for scale in (33, 109):
        scale_items = [
            (f"{scale}M:{arm}", tex_lbl, f"{scale}M {md_lbl}")
            for arm, tex_lbl, md_lbl in JEPA_ARMS
            if f"{scale}M:{arm}" in flickr or f"{scale}M:{arm}" in caption
        ]
        if scale_items:
            tex_lines.append(r"\midrule")
            add_group(f"JEPA family ({scale}M)", scale_items)

    return dict(
        id="table-8",
        label="tab:report-platonic-flickr",
        caption="Zero-Shot Retrieval and Caption Generation Transfer on Flickr30k",
        summary=summary,
        markdown=_render_md_table(
            "Table 8: Zero-Shot Retrieval and Caption Generation on Flickr30k",
            headers,
            md_rows,
        ),
        latex=_render_ieee_table(
            "Zero-Shot Retrieval and Caption Generation Transfer on Flickr30k",
            "tab:report-platonic-flickr",
            "@{}Xcccc@{}",
            tex_headers,
            tex_lines,
        ),
    )


def build_table9_ood(root, spec):
    """Table 9: Generalization beyond intervened words & categories on filtered Flickr30k splits."""
    flickr = spec.get("flickr", {})
    if not flickr:
        return None
    headers = [
        "Method",
        "All FOSCTTM",
        "All R@1",
        'No "Red"/"Blue" FOSCTTM',
        'No "Red"/"Blue" R@1',
        "No Trained Cat. FOSCTTM",
        "No Trained Cat. R@1",
    ]
    tex_headers = [
        "Method",
        r"All FOSCTTM $\downarrow$",
        r"All R@1 $\uparrow$",
        r"No R/B FOSCTTM $\downarrow$",
        r"No R/B R@1 $\uparrow$",
        r"No Cat. FOSCTTM $\downarrow$",
        r"No Cat. R@1 $\uparrow$",
    ]
    md_rows, tex_lines, summary = [], [], {}

    def add_group(title, items, *, ref=False):
        tex_lines.append(rf"\multicolumn{{7}}{{@{{}}l}}{{\textit{{{title}}}}} \\")
        for key, label_tex, label_md in items:
            if key not in flickr:
                continue
            paths = flickr[key] if isinstance(flickr[key], list) else [flickr[key]]
            splits = {grp: _collect_flickr_entry(root, paths, grp) for grp, _ in OOD_GROUPS}
            summary[key] = splits
            vals = []
            for grp, _ in OOD_GROUPS:
                vals.extend([splits[grp]["foscttm"], splits[grp]["r1"]])
            md_rows.append([label_md, *(_fmt_md(v) for v in vals)])
            tex_lines.append(
                label_tex
                + " & "
                + " & ".join(_fmt_tex(v, italic=ref) for v in vals)
                + r" \\"
            )

    add_group(
        "Upper-bound references",
        [
            ("Procrustes", r"\textit{Procrustes}~\cite{schoenemann1966procrustes}", "*Procrustes*"),
            ("CLIP B/32", r"\textit{CLIP B/32}~\cite{radford2021clip}", "*CLIP B/32*"),
        ],
        ref=True,
    )
    tex_lines.append(r"\midrule")
    add_group(
        "Mainstream language models",
        [
            (name, rf"{name}~\cite{{{CITATIONS[name]}}}", name)
            for name in ("MPNet", "Qwen3-8B")
        ],
    )
    jepa_33 = [
        (f"33M:{arm}", tex_lbl, f"33M {md_lbl}")
        for arm, tex_lbl, md_lbl in JEPA_ARMS
        if f"33M:{arm}" in flickr
    ]
    if jepa_33:
        tex_lines.append(r"\midrule")
        add_group("JEPA family (33M)", jepa_33)

    return dict(
        id="table-9",
        label="tab:report-platonic-ood",
        caption="Generalization Beyond Intervened Words and Categories on Filtered Flickr30k Splits",
        summary=summary,
        markdown=_render_md_table(
            "Table 9: Generalization on Filtered Flickr30k Splits", headers, md_rows
        ),
        latex=_render_ieee_table(
            "Generalization Beyond Intervened Words and Categories on Filtered Flickr30k Splits",
            "tab:report-platonic-ood",
            "@{}Xcccccc@{}",
            tex_headers,
            tex_lines,
        ),
    )


def build_fig13_stability(table7, table8, table9):
    """Fig. 13: Multi-seed unpaired alignment stability distributions (Proposition 8)."""
    panels = {}
    if table7 is not None:
        panels["coco"] = {
            k: v["foscttm"] for k, v in table7["summary"].items() if v.get("foscttm")
        }
    if table8 is not None:
        panels["flickr"] = {
            k: v["foscttm"] for k, v in table8["summary"].items() if v.get("foscttm")
        }
    if table9 is not None:
        panels["flickr_filtered_33m"] = {
            k: {grp: splits[grp]["foscttm"] for grp, _ in OOD_GROUPS}
            for k, splits in table9["summary"].items()
            if k.startswith("33M:") or k in ("Procrustes", "Qwen3-8B")
        }
    if not panels:
        return None
    return dict(
        id="fig-13",
        label="fig:prh-stability-ood",
        title="Unpaired Alignment Stability Across Independent Runs (Proposition 8)",
        units="FOSCTTM (1e-4)",
        panels=panels,
    )


def build(root, spec, output):
    """Build Tables 7-9 and Fig. 13 stability data from external evaluation outputs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    t7 = build_table7_coco(root, spec)
    t8 = build_table8_flickr(root, spec)
    t9 = build_table9_ood(root, spec)
    for item in (t7, t8, t9):
        if item is None:
            continue
        name = item["id"]
        (output / f"{name}.tex").write_text(item["latex"], encoding="utf-8")
        (output / f"{name}.md").write_text(item["markdown"], encoding="utf-8")
        write_json(output / f"{name}.json", {k: v for k, v in item.items() if k not in ("latex", "markdown")})
        artifacts[name] = dict(tex=f"{name}.tex", md=f"{name}.md", entries=len(item["summary"]))

    fig13 = build_fig13_stability(t7, t8, t9)
    if fig13 is not None:
        write_json(output / "fig-13-stability.json", fig13)
        artifacts["fig-13"] = dict(json="fig-13-stability.json", panels=sorted(fig13["panels"]))
    return artifacts
