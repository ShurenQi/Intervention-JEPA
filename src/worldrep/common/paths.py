"""Workspace, input and output paths."""

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PACKAGE_ROOT.parents[1]
CONFIG_ROOT = PROJECT_ROOT / "configs/internal"
INTERNAL_INITIALIZATION = Path("assets/initialization/internal")


def workspace_root():
    value = Path(os.environ.get("WORLDREP_WORKSPACE", str(Path.cwd())))
    if not value.is_absolute():
        raise ValueError("WORLDREP_WORKSPACE must be absolute")
    return value.resolve()


def asset_root():
    return Path(
        os.environ.get(
            "WORLDREP_INTERNAL_ASSETS", str(workspace_root() / INTERNAL_INITIALIZATION)
        )
    ).resolve()


def data_root():
    return Path(
        os.environ.get("WORLDREP_DATA_ROOT", str(workspace_root() / "datasets"))
    ).resolve()


def local_path(value):
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    name = path.as_posix()
    if path.parts and path.parts[0] in ("models", "results", "references"):
        return asset_root() / path
    if path.parts and path.parts[0] == "data":
        if name in ("data/imagenet100/index.json", "data/imagenet100/classes.txt"):
            return asset_root() / path
        return data_root() / Path(*path.parts[1:])
    if path.parts and path.parts[0] in ("outputs", "logs"):
        category = path.parts[0]
        result = (workspace_root() / category / Path(*path.parts[1:])).resolve()
        if not result.is_relative_to(workspace_root() / category):
            raise ValueError("Path escaped declared storage")
        return result
    raise ValueError("Unknown logical internal input: " + name)


def metrics_path(directory):
    directory = Path(directory).resolve()
    root = workspace_root()
    return (
        root / "logs" / directory.relative_to(root / "outputs") / "metrics.jsonl"
        if directory.is_relative_to(root / "outputs")
        else directory / "metrics.jsonl"
    )
