import argparse
import importlib
import sys

from worldrep import __version__

DOMAINS = {
    "init": "worldrep.initialization",
    "internal": "worldrep.experiments.internal.cli",
    "external": "worldrep.experiments.external.cli",
    "report": "worldrep.reporting.cli",
}


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="worldrep",
        description="Intervention JEPA training, evaluation, and reporting.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("domain", nargs="?", choices=tuple(DOMAINS))
    argv = list(sys.argv[1:] if argv is None else argv)
    boundary = next(
        (i + 1 for i, item in enumerate(argv) if item in DOMAINS),
        len(argv),
    )
    args = parser.parse_args(argv[:boundary])
    if args.domain is None:
        parser.print_help()
        return 0
    return importlib.import_module(DOMAINS[args.domain]).main(argv[boundary:])


def console():
    main()
