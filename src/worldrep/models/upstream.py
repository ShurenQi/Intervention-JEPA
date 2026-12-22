"""Pinned PRH dependencies and dataset locations."""

from __future__ import annotations
from contextlib import contextmanager
from pathlib import Path
import os
import sys
import subprocess
import importlib
import importlib.util
from worldrep.common.io import sha256
from worldrep.common.runtime import offline_mode

UPSTREAM_COMMIT = "a2b9949fa907d4fbe562742d4b1ffa7205ab7427"
SOLVER_SEEDS = (734796314, 576165995, 2197670066, 839703249, 2584932063)


def source_root(root, source=None):
    """Resolve the installed PRH checkout or an explicitly supplied source directory."""
    selected = source or os.environ.get("WORLDREP_PRH_SOURCE")
    if selected:
        path = Path(selected)
        return path if path.is_absolute() else Path(root) / path
    spec = importlib.util.find_spec("prh")
    if spec is None or not spec.origin:
        raise FileNotFoundError(
            "Install the pinned author PRH package or pass --upstream with its checkout"
        )
    return Path(spec.origin).resolve().parents[1]


def environment(root):
    root = Path(root).resolve()
    data = (
        Path(os.environ.get("WORLDREP_DATA_ROOT", root / "datasets"))
        .expanduser()
        .resolve()
    )
    base = data / "prh/official"
    cache = base / "hf-cache"
    hub = Path(os.environ.get("HF_HOME", cache))
    values = dict(
        PRH_RECAP=str(base / "recap"),
        PRH_ROSETTA=str(base / "rosetta"),
        PRH_FLICKR=str(base / "flickr30k"),
        PRH_COCO=str(base / "coco-text"),
        PRH_COCO5K=str(data / "prh/coco5k"),
        UNPAIRED_ROSETTA_RAW=str(base / "rosetta/raw"),
        HF_HOME=str(hub),
        HF_HUB_CACHE=str(hub / "hub"),
        HF_DATASETS_CACHE=str(hub / "datasets"),
        TMPDIR=str(root / ".cache/tmp"),
    )
    return {key: os.environ.get(key, value) for key, value in values.items()}


@contextmanager
def dataset_environment(root):
    """Provide dataset locations and cache settings for PRH."""
    values = environment(root)
    Path(values["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    if offline_mode():
        values.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    previous_environment = {key: os.environ.get(key) for key in values}
    try:
        os.environ.update(values)
        yield
    finally:
        for key, value in previous_environment.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def verify_prh_source(upstream):
    folder = Path(upstream).resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(folder), "rev-parse", "HEAD"], text=True
    ).strip()
    dirty = subprocess.check_output(
        ["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=no"],
        text=True,
    ).strip()
    if commit != UPSTREAM_COMMIT or dirty:
        raise ValueError("Require unchanged PRH author source at " + UPSTREAM_COMMIT)
    if (
        not (folder / "train.py").is_file()
        or not (folder / "prh/pairfree.py").is_file()
    ):
        raise FileNotFoundError(
            "The complete author training/evaluation source is required"
        )
    return dict(
        commit=commit,
        train_sha256=sha256(folder / "train.py"),
        pairfree_sha256=sha256(folder / "prh/pairfree.py"),
    )


@contextmanager
def mapped_recap_columns(data):
    """Provide Recap caption columns through shared memory-mapped storage."""
    previous_initializer = data.RecapText.__init__

    def initialize(
        self,
        n_files,
        caption_views=False,
        root=None,
        shard=(0, 1),
        keys=data.RECAP_KEYS,
    ):
        from multiprocessing import get_start_method
        from worldrep.data.recap import mapped_columns

        if sys.platform != "linux" or get_start_method() != "fork":
            raise ValueError("Recap training requires Linux fork workers")
        base = Path(root or data.RECAP)
        files = sorted((base / "data/train_data").glob("train-*.parquet"))[:n_files]
        files = files[shard[0] :: shard[1]]
        cache = Path(os.environ.get("WORLDREP_RECAP_CACHE", base / ".cache/arrow-ipc"))
        if not cache.is_absolute():
            raise ValueError("The Recap IPC cache must have an absolute location")
        self.cols = mapped_columns(files, keys, cache_root=cache)
        self.caption_views, self.tok = caption_views, None

    data.RecapText.__init__ = initialize
    try:
        yield
    finally:
        data.RecapText.__init__ = previous_initializer


def rosetta_prompts():
    """Read class prompts from the installed, pinned Rosetta implementation."""
    from modalities.image_captions.datasets import class_texts

    return {
        name: [text for group in class_texts(name) for text in group]
        for name in ("CIFAR-10", "CIFAR-100", "ImageNet-100")
    }


@contextmanager
def pinned_class_prompts(pairfree):
    """Keep class-prompt source separate from the upstream benchmark storage."""
    previous = pairfree.prompts
    pairfree.prompts = rosetta_prompts
    try:
        yield
    finally:
        pairfree.prompts = previous


@contextmanager
def prh_modules(upstream):
    """Provide the pinned PRH training and evaluation modules."""
    upstream = Path(upstream).resolve()
    provenance = verify_prh_source(upstream)
    loaded_package = sys.modules.get("prh")
    if (
        loaded_package is not None
        and Path(loaded_package.__file__).resolve().parent != upstream / "prh"
    ):
        raise RuntimeError("The loaded PRH package differs from the pinned source")
    previous_search_path = list(sys.path)
    previous_directory = Path.cwd()
    try:
        sys.path.insert(0, str(upstream))
        os.chdir(upstream)
        from worldrep.models.identity import pinned_dependencies

        data = importlib.import_module("prh.data")
        with (
            pinned_dependencies(importlib.import_module("prh.models"), data),
            mapped_recap_columns(data),
        ):
            module = importlib.import_module("prh.pairfree")
            if Path(module.__file__).resolve() != upstream / "prh/pairfree.py":
                raise RuntimeError(
                    "The loaded pairfree implementation is not the pinned author file"
                )
            with pinned_class_prompts(module):
                yield module, provenance
    finally:
        os.chdir(previous_directory)
        sys.path[:] = previous_search_path


@contextmanager
def context(root, source=None):
    from worldrep.common.runtime import numeric_environment

    numeric_environment()
    source = source_root(root, source)
    with dataset_environment(root), prh_modules(Path(source)) as value:
        yield value
