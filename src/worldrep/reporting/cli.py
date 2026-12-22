"""CLI for building core paper tables (Tables 2, 3, 5-9) and figure summaries (Figs. 6, 13)."""

import argparse
import json
from pathlib import Path

from worldrep.common.io import write_json
from worldrep.reporting import external as external_report
from worldrep.reporting import internal as internal_report


def build(results_path, output):
    """Build available internal and/or external core paper artifacts from results.json."""
    results_path = Path(results_path).resolve()
    spec = json.loads(results_path.read_text(encoding="utf-8"))
    root = results_path.parent
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    summary = {"results": str(results_path), "output": str(output), "artifacts": {}}
    if spec.get("internal"):
        summary["artifacts"]["internal"] = internal_report.build(
            root, spec["internal"], output / "internal"
        )
    if spec.get("external"):
        summary["artifacts"]["external"] = external_report.build(
            root, spec["external"], output / "external"
        )
    if not summary["artifacts"]:
        raise ValueError("results.json must contain an 'internal' and/or 'external' section")
    write_json(output / "report.json", summary)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="worldrep report", description=__doc__)
    parser.add_argument(
        "--results",
        type=Path,
        required=True,
        help="Path to results.json indexing completed experiment outputs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Directory for generated English IEEEtran .tex, Markdown .md, and JSON summaries",
    )
    args = parser.parse_args(argv)
    report = build(args.results, args.output)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
