"""Top-level command-line interface for Intervention JEPA (worldrep)."""

import argparse
import importlib
import sys

from worldrep import __version__

DOMAINS = {
    "init": "worldrep.initialization",
    "initialize": "worldrep.initialization",
    "internal": "worldrep.experiments.internal.cli",
    "external": "worldrep.experiments.external.cli",
    "report": "worldrep.reporting.cli",
    "paper": "worldrep.reporting.cli",
    "verify": "worldrep.verification",
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="worldrep",
        description=(
            "Intervention JEPA: core visual-world (internal) and cross-modal "
            "Platonic consistency (external) experiments."
        ),
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "domain",
        nargs="?",
        choices=("init", "internal", "external", "report", "verify"),
        help=(
            "init: download/verify public vision checkpoint | "
            "internal: visual-world experiments (Tables 2,3,5,6; Fig. 6) | "
            "external: cross-modal experiments (Tables 7-9; Fig. 13) | "
            "report: build English IEEEtran tables and figure summaries | "
            "verify: check package layering and import integrity"
        ),
    )
    argv = list(sys.argv[1:] if argv is None else argv)
    boundary = next(
        (i + 1 for i, item in enumerate(argv) if item in DOMAINS),
        len(argv),
    )
    if boundary <= len(argv) and boundary > 0 and argv[boundary - 1] in ("initialize", "paper"):
        domain = argv[boundary - 1]
        remaining = argv[boundary:]
        return importlib.import_module(DOMAINS[domain]).main(remaining)

    args = parser.parse_args(argv[:boundary])
    remaining = argv[boundary:]
    if args.domain is None:
        parser.print_help()
        return 0
    return importlib.import_module(DOMAINS[args.domain]).main(remaining)


def console():
    """Run the installed worldrep CLI entry point."""
    main()
