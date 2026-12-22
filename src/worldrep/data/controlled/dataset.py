"""ImageNet indexing and controlled image observations."""

from dataclasses import fields
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
import torch.nn.functional as F
from worldrep.data.controlled.protocol import RigidProtocol
from worldrep.data.controlled.protocol import State
from worldrep.data.controlled.protocol import ControlledBatch
from worldrep.data.controlled.protocol import PredictionQuery
from worldrep.data.controlled.protocol import SamplingMap
from worldrep.data.controlled.protocol import SAMPLING_VERSION
from worldrep.data.controlled.protocol import make_batch
from worldrep.data.controlled.protocol import sample_actions
from worldrep.data.controlled.protocol import srgb_to_linear
from worldrep.data.controlled.protocol import render

from worldrep.common.paths import local_path


def build_protocol(cfg):
    values = dict(cfg["protocol"])
    family = values.pop("family", "rotation-mirror-v1")
    if family != "rotation-mirror-v1":
        raise ValueError("Unknown intervention protocol family")
    for key in ("mean", "std", "image_hw"):
        values[key] = tuple(values[key])
    return RigidProtocol(**values)


def _annotation_label(value):

    return " ".join(str(value).casefold().replace("_", " ").split())


def _box_annotation(path, synset, class_names=(), *, image_size=None):
    if path is None:
        return []
    root = ET.parse(path).getroot()
    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))
    if image_size is not None and tuple(image_size) != (width, height):
        raise ValueError("Image/annotation size mismatch: " + str(path))
    accepted = {_annotation_label(name) for name in (synset, *class_names)}
    result = []
    for obj in root.findall("object"):
        if _annotation_label(obj.findtext("name", "")) not in accepted:
            continue
        box = [
            float(obj.findtext("bndbox/" + key))
            for key in ("xmin", "ymin", "xmax", "ymax")
        ]
        x0, y0, x1, y1 = box
        if not (0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height):
            raise ValueError("Invalid annotation in " + str(path))

        result.append(
            [
                2 * max(x0 - 1, 0) / width - 1,
                2 * max(y0 - 1, 0) / height - 1,
                2 * x1 / width - 1,
                2 * y1 / height - 1,
            ]
        )
    return result


def content_signature(path):
    """Identify the decoded RGB image and its dimensions."""
    with Image.open(path) as original:
        rgb = original.convert("RGB")
        rgb.load()
        if min(rgb.size) < 3:
            raise ValueError("Original is too small: " + str(path))
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def _unique_originals(records):
    """Deduplicate image content, retaining official validation records first."""
    groups = {}
    for record in records:
        groups.setdefault(record["content_sha256"], []).append(record)
    excluded = []
    for content, copies in groups.items():
        if len(copies) == 1:
            continue
        tests = [r for r in copies if r["split"] == "test"]
        if len(tests) > 1:
            raise ValueError("Duplicate content inside official validation: " + content)

        canonical = tests[0] if tests else min(copies, key=lambda r: r["id"])
        for record in copies:
            if record is not canonical:
                excluded.append(
                    dict(
                        id=record["id"],
                        image=record["image"],
                        canonical_id=canonical["id"],
                        content_sha256=content,
                    )
                )
    removed = {r["id"] for r in excluded}
    return [r for r in records if r["id"] not in removed], excluded


def prepare_index(cfg):
    raw = local_path(cfg["data"]["raw"])
    index_path = local_path(cfg["data"]["index"])
    classes = local_path(cfg["data"]["classes"]).read_text(encoding="utf-8").split()
    if len(classes) != 100 or len(set(classes)) != 100:
        raise ValueError("ImageNet-100 requires the fixed 100 unique synsets")
    missing = [c for c in classes if not (raw / "train" / c).is_dir()]
    if missing:
        raise ValueError(
            "Missing training class folders under "
            + str(raw / "train")
            + "; first missing: "
            + ", ".join(missing[:5])
        )
    annotations = {}
    for split in ("train", "val"):
        directory = raw / "annotations" / split
        annotations[split] = {p.stem: p for p in directory.rglob("*.xml")}
    validation_by_id = None
    flat_validation = list((raw / "val").glob("*.JPEG"))
    kit = raw / "devkit" / "data"
    class_names = {}
    meta = None
    if (kit / "meta.mat").exists() or flat_validation:
        from scipy.io import loadmat

        meta = loadmat(kit / "meta.mat", simplify_cells=True)["synsets"]
        class_names = {
            row["WNID"]: str(row["words"]).split(",")
            for row in meta
            if int(row["num_children"]) == 0
        }
    if flat_validation:
        id_to_synset = {
            int(row["ILSVRC2012_ID"]): row["WNID"]
            for row in meta
            if int(row["num_children"]) == 0
        }
        gt = [
            int(x)
            for x in (kit / "ILSVRC2012_validation_ground_truth.txt")
            .read_text(encoding="utf-8")
            .split()
        ]
        validation_by_id = {
            p: id_to_synset[gt[int(p.stem.rsplit("_", 1)[1]) - 1]]
            for p in flat_validation
        }
    records = []
    fraction = float(cfg["data"]["dev_fraction"])
    if not 0 < fraction < 1:
        raise ValueError("Development fraction must be between zero and one")
    stats = {}
    for label, synset in enumerate(classes):
        stats[synset] = {}
        for original_split in ("train", "val"):
            if original_split == "val" and validation_by_id is not None:
                images = sorted(p for p, c in validation_by_id.items() if c == synset)
            else:
                images = sorted(
                    p
                    for p in (raw / original_split / synset).glob("*")
                    if p.suffix.lower() in {".jpeg", ".jpg", ".png"}
                )
            if not images:
                raise ValueError("No " + original_split + " images for " + synset)
            for image in images:
                identity = original_split + ":" + synset + ":" + image.stem
                dev_hash = (
                    int(hashlib.sha256(identity.encode()).hexdigest()[:16], 16) / 2**64
                )
                split = (
                    ("dev" if dev_hash < fraction else "train")
                    if original_split == "train"
                    else "test"
                )
                annotation = annotations[original_split].get(image.stem)
                image_size = None
                if annotation is not None:
                    with Image.open(image) as opened:
                        image_size = opened.size
                boxes = _box_annotation(
                    annotation,
                    synset,
                    class_names.get(synset, ()),
                    image_size=image_size,
                )
                records.append(
                    dict(
                        id=identity,
                        image=(
                            Path(cfg["data"]["raw"]) / image.relative_to(raw)
                        ).as_posix(),
                        label=label,
                        split=split,
                        boxes=boxes,
                    )
                )
                counts = stats[synset].setdefault(split, dict(images=0, annotated=0))
                counts["images"] += 1
                counts["annotated"] += bool(boxes)
    if len({r["id"] for r in records}) != len(records):
        raise ValueError("Duplicate original image IDs")
    source_originals = len(records)

    with ThreadPoolExecutor(max_workers=4) as executor:
        for start in range(0, len(records), 1000):
            chunk = records[start : start + 1000]
            signatures = executor.map(
                content_signature, [local_path(r["image"]) for r in chunk]
            )
            for record, content in zip(chunk, signatures):
                record["content_sha256"] = content
            done = min(start + 1000, len(records))
            if done % 10000 == 0 or done == len(records):
                print("Decoded and fingerprinted", done, "/", len(records), flush=True)
    records, excluded = _unique_originals(records)
    stats = {synset: {} for synset in classes}
    for record in records:
        counts = stats[classes[record["label"]]].setdefault(
            record["split"], dict(images=0, annotated=0)
        )
        counts["images"] += 1
        counts["annotated"] += bool(record["boxes"])
    index = dict(
        classes=classes,
        counts=stats,
        records=records,
        content_protocol="decoded-rgb-unique-v1",
        source_originals=source_originals,
        excluded_duplicates=excluded,
        deduplication="decoded RGB with dimensions; official val first, then smallest original ID",
        class_source="https://github.com/HobbitLong/CMC/blob/master/imagenet100.txt",
        splits="original train -> deterministic train/dev; official val -> test",
        seed=cfg["seed"],
        dev_fraction=fraction,
    )
    annotated = sum(bool(r["boxes"]) for r in records)
    print(
        "Indexed",
        len(records),
        "unique originals;",
        annotated,
        "have localization annotations;",
        len(excluded),
        "duplicate aliases excluded.",
        flush=True,
    )
    if not annotated:
        raise ValueError(
            "No real localization annotations: the paper's task experiments require them"
        )
    index_path.parent.mkdir(parents=True, exist_ok=True)
    index_path.write_text(json.dumps(index, ensure_ascii=False), encoding="utf-8")
    return index


def collate_worlds(samples):
    first = samples[0]
    if any(s.split != first.split for s in samples):
        raise ValueError("Never mix train/development/test in a batch")

    def cat_map(values):
        return SamplingMap(
            torch.cat([x.grid for x in values]), torch.cat([x.valid for x in values])
        )

    values = {}
    for item in fields(ControlledBatch):
        name = item.name
        xs = [getattr(s, name) for s in samples]
        if name == "image_ids":
            values[name] = tuple(i for x in xs for i in x)
        elif name == "split":
            values[name] = first.split
        elif name == "pullback":
            values[name] = cat_map(xs)
        elif name in {"action_query", "intervention_query"}:
            values[name] = PredictionQuery(
                torch.cat([x.condition for x in xs]), cat_map([x.mapping for x in xs])
            )
        else:
            values[name] = torch.cat(xs)
    if len(set(values["image_ids"])) != len(values["image_ids"]):
        raise ValueError("Distinct originals are required within each batch")
    return ControlledBatch(**values)


class ControlledImageNet(Dataset):
    def __init__(self, cfg, split, *, image_loader=None):
        self.image_loader = image_loader or Image.open
        self.cfg, self.split, self.epoch = cfg, split, 0
        self.protocol = build_protocol(cfg)
        path = local_path(cfg["data"]["index"])
        if not path.exists():
            raise ValueError(
                "Data index is missing. Run 'worldrep internal representation --action prepare "
                "--workspace <WORKSPACE> --data-root <DATA_ROOT> --output outputs/worldrep/representation'"
            )
        self.fingerprint = hashlib.sha256(
            (SAMPLING_VERSION + ":rotation-mirror-v1").encode()
            + b"\n"
            + path.read_bytes()
        ).hexdigest()
        index = json.loads(path.read_text(encoding="utf-8"))
        self.records = [r for r in index["records"] if r["split"] == split]
        if not self.records:
            raise ValueError("No originals in split " + split)

    def __len__(self):
        return len(self.records)

    def set_epoch(self, epoch):
        self.epoch = epoch

    def world(self, index, *, context=None):
        """Load source pixels and sample a starting state for the current image and epoch."""
        record = self.records[index]
        seed_text = str(self.cfg["seed"]) + ":" + record["id"] + ":" + str(self.epoch)
        if context is not None:
            if not isinstance(context, int) or context < 0:
                raise ValueError("Relation context must be a nonnegative integer")

            if context:
                seed_text += ":relation-context-v1:" + str(context)
        rng = torch.Generator().manual_seed(
            int(hashlib.sha256(seed_text.encode()).hexdigest()[:16], 16) % (2**63 - 1)
        )
        with self.image_loader(local_path(record["image"])) as opened:
            image = torch.from_numpy(
                np.array(opened.convert("RGB"), copy=True)
            ).permute(2, 0, 1)
        image = srgb_to_linear(image.float().unsqueeze(0) / 255)
        if min(image.shape[-2:]) < 3:
            raise ValueError("Original is too small: " + record["id"])

        if torch.rand((), generator=rng) < self.cfg["data"]["shared_blur_probability"]:
            image = F.avg_pool2d(F.pad(image, (1, 1, 1, 1), mode="reflect"), 3, 1)
        p = self.protocol
        extent_min, extent_max = self.cfg["data"]["view_extent"]
        extent = extent_min + float(torch.rand((), generator=rng)) * (
            extent_max - extent_min
        )

        margin = 1 - extent * (1.0 + p.action_radius) - 1 / min(image.shape[-2:])
        if margin <= 0:
            raise ValueError(
                "View extent/action support exceeds original-image boundaries"
            )
        center = (torch.rand(2, generator=rng) * 2 - 1) * margin
        s = State.initial(center[None], torch.eye(2)[None] * extent)
        action = sample_actions(1, p, s.c, generator=rng)

        drawn_g = int(torch.randint(4, (), generator=rng))
        boxes = torch.tensor(record["boxes"] or [[0.0, 0.0, 0.0, 0.0]]).reshape(
            1, -1, 4
        )
        return image, s, action, drawn_g, boxes

    def make(self, index, primitive=None, *, context=None):
        image, s, action, drawn_g, boxes = self.world(index, context=context)
        record, p = self.records[index], self.protocol
        if primitive is not None:
            p.validate_primitive(primitive)
        g = torch.tensor(
            [drawn_g if primitive is None else int(primitive)], dtype=torch.long
        )
        return make_batch(
            image,
            s,
            action,
            g,
            p,
            boxes,
            (record["id"],),
            self.split,
            require_object_visibility=False,
        )

    def make_many(self, index, contexts):
        """Generate every primitive at each independently seeded starting state."""
        if self.split != "train" or not isinstance(contexts, int) or contexts < 1:
            raise ValueError(
                "Expanded relation worlds require TRAIN and positive contexts"
            )
        result = []
        record, p = self.records[index], self.protocol
        for context in range(contexts):
            image, state, action, drawn_g, boxes = self.world(index, context=context)
            source = render(image, state, p, boxes)
            acted = render(image, state.act(action), p, boxes)

            for offset in range(len(p.primitives)):
                g = torch.tensor(
                    [(drawn_g + offset) % len(p.primitives)], dtype=torch.long
                )
                result.append(
                    make_batch(
                        image,
                        state,
                        action,
                        g,
                        p,
                        boxes,
                        (record["id"],),
                        self.split,
                        require_object_visibility=False,
                        source_render=source,
                        action_render=acted,
                    )
                )
        return tuple(result)

    def __getitem__(self, index):
        return self.make(index)
