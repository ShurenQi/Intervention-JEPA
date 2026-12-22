"""Acquire the declared public vision checkpoint and the ImageNet-100 protocol."""

import argparse
import os
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

from worldrep.common.io import read_json
from worldrep.common.io import sha256
from worldrep.common.io import write_json
from worldrep.common.paths import INTERNAL_INITIALIZATION


CONFIG_ROOT = Path(__file__).resolve().parents[2] / "configs"


def prepare(asset_root, *, checkpoint=None, config=None, classes=None, offline=False):
    asset_root = Path(asset_root).expanduser().resolve()
    spec = read_json(config or CONFIG_ROOT / "initialization/vision.json")
    directory = asset_root / "models/pretrained/lejepa_vits16"
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / spec["file"]

    def verify(path):
        if path.stat().st_size != spec["bytes"] or sha256(path) != spec["sha256"]:
            raise ValueError(
                "The public initialization checkpoint differs from the declared weights: "
                + str(path)
            )

    if target.exists():
        verify(target)
    else:
        temporary = target.with_suffix(target.suffix + ".partial")
        try:
            if checkpoint is not None:
                source = Path(checkpoint).expanduser().resolve()
                verify(source)
                shutil.copyfile(source, temporary)
            else:
                if offline:
                    raise FileNotFoundError(
                        "Provide the declared public checkpoint with --checkpoint in offline mode"
                    )
                endpoint = os.environ.get(
                    "HF_ENDPOINT", "https://huggingface.co"
                ).rstrip("/")
                revision = urllib.parse.quote(spec["revision"], safe="")
                url = (
                    endpoint
                    + "/"
                    + spec["repo"]
                    + "/resolve/"
                    + revision
                    + "/"
                    + spec["file"]
                )
                with (
                    urllib.request.urlopen(url, timeout=60) as source,
                    temporary.open("wb") as output,
                ):
                    shutil.copyfileobj(source, output)
            verify(temporary)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    write_json(directory / "manifest.json", spec)
    class_source = Path(classes or CONFIG_ROOT / "data/imagenet100.txt")
    names = class_source.read_text(encoding="utf-8").split()
    if len(names) != 100 or len(set(names)) != 100:
        raise ValueError("The protocol requires the ordered 100 ImageNet synsets")
    class_target = asset_root / "data/imagenet100/classes.txt"
    class_target.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(names) + "\n"
    if (
        class_target.exists()
        and class_target.read_text(encoding="utf-8").split() != names
    ):
        raise ValueError("The existing class order differs from the declared protocol")
    class_target.write_text(content, encoding="utf-8")
    result = {
        "state": "completed",
        "checkpoint": str(target),
        "sha256": spec["sha256"],
        "classes": str(class_target),
        "publisher": spec["repo"],
        "revision": spec["revision"],
    }
    write_json(asset_root / "initialization.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path.cwd())
    parser.add_argument("--asset-root", type=Path)
    parser.add_argument(
        "--checkpoint", type=Path, help="Local copy of the declared public weights"
    )
    parser.add_argument("--config", type=Path)
    parser.add_argument("--classes", type=Path)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args(argv)
    import json

    result = prepare(
        args.asset_root or args.workspace / INTERNAL_INITIALIZATION,
        checkpoint=args.checkpoint,
        config=args.config,
        classes=args.classes,
        offline=args.offline,
    )
    print(json.dumps(result))
    return result
