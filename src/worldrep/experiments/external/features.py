"""Representation features for consistency and downstream tasks."""

from pathlib import Path
from importlib.resources import files
import csv
import json
import os
import re
from worldrep.common.io import identity
from worldrep.common.io import read_json
from worldrep.common.io import write_json
from worldrep.common.io import write_tensor
from worldrep.data.records import checked_path
from worldrep.data.records import read_bound
from worldrep.data.features import load_rows, load_tensor
from worldrep.common.runtime import binding


def coco_rows(annotation, images, root):
    from worldrep.data.records import coco_groups

    rows = coco_groups(annotation, root)
    folder = checked_path(images, root)
    paths = [folder / name for name in rows["file_names"]]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    return dict(
        photo_ids=rows["photo_ids"], references=rows["references"], images=paths
    )


def flickr_rows(annotation, images, root, split, photo_ids=None):
    folder = checked_path(images, root)
    with checked_path(annotation, root).open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["split"] == split]
    lookup = {int(Path(row["filename"]).stem): row for row in rows}
    if len(lookup) != len(rows):
        raise ValueError("Flickr split contains a repeated photograph")
    selected = list(lookup) if photo_ids is None else list(photo_ids)
    references = [json.loads(lookup[key]["raw"]) for key in selected]
    if any(
        len(group) != 5 or any(not text.strip() for text in group)
        for group in references
    ):
        raise ValueError("Flickr requires five nonempty references per photograph")
    return dict(
        photo_ids=selected,
        references=references,
        images=[folder / lookup[key]["filename"] for key in selected],
    )


def image_features(paths, encoder, device, batch_size, dtype):
    """Encode image paths or labelled dataset rows in the same indexed batches."""
    import torch
    from PIL import Image

    output = []
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for index in range(start, min(start + batch_size, len(paths))):
                value = paths[index]
                if isinstance(value, tuple):
                    value = value[0]
                if isinstance(value, (str, Path)):
                    with Image.open(value) as original:
                        images.append(encoder.transform(original.convert("RGB")))
                else:
                    images.append(encoder.transform(value))
            with torch.autocast(
                device_type=torch.device(device).type,
                dtype=dtype,
                enabled=dtype != torch.float32,
            ):
                output.append(
                    encoder.module(torch.stack(images).to(device)).to(dtype).cpu()
                )
    return torch.cat(output)


def classification_text_rows(encoder, prompts, kind, batch_size):
    """Group class prompts before applying model-specific pooling."""
    from worldrep.models.encoders import encode_rows
    from worldrep.models.encoders import grouped_rows

    if kind == "qwen":
        return grouped_rows(encoder, prompts, batch_size)
    if kind == "qwen_embedding":
        return encoder.raw_grouped(prompts).cpu()
    rows = encode_rows(
        encoder, [text for group in prompts for text in group], batch_size
    )
    if len(prompts[0]) > 1:
        rows = rows.reshape(len(prompts), len(prompts[0]), -1)
    return rows.bfloat16()


def prepare(root, recipe, inputs, output, device="cpu"):
    """Encode images with DINOv2 mean tokens and texts with the selected pooling rule."""
    import torch
    from worldrep.models.encoders import build_encoder
    from worldrep.models.encoders import grouped_rows
    from worldrep.models.encoders import encode_rows
    from worldrep.models.encoders import checkpoint_location
    from worldrep.data.records import evaluation_groups
    from worldrep.data.records import known_overlaps
    from worldrep.data.preparation import ALIASES
    from modalities.image_captions.encoders import vision_encoder
    from modalities.image_captions import datasets
    from prh.models import tokenizer

    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    batch = recipe.get("batch_size", 128)
    image_batch = recipe.get("image_batch_size", 64)
    tasks = set(recipe.get("tasks", ("coco", "classification", "flickr", "caption")))
    checkpoint = checkpoint_location(
        recipe.get("kind", "jepa"), inputs["checkpoint"], root
    )
    encoder = build_encoder(recipe.get("kind", "jepa"), checkpoint, device, batch)
    dtype = getattr(torch, recipe.get("image_precision", "float32"))
    vision = None
    shared = inputs.get("vision", {})
    checkpoint_path = Path(checkpoint)
    if checkpoint_path.is_dir():
        from worldrep.common.io import sha256

        model_files = sorted(
            path
            for path in checkpoint_path.rglob("*")
            if path.is_file()
            and path.suffix
            in (".safetensors", ".bin", ".json", ".txt", ".model", ".tiktoken")
        )
        model_identity = dict(
            path=str(checkpoint_path),
            files={
                str(path.relative_to(checkpoint_path)): sha256(path)
                for path in model_files
            },
        )
    else:
        model_identity = (
            binding(checkpoint_path) if checkpoint_path.is_file() else str(checkpoint)
        )
    pooling = dict(
        class_prompts=(
            "native grouped trajectories"
            if recipe.get("kind") == "qwen"
            else "individual prompt rows"
        )
    )
    if recipe.get("kind") == "qwen":
        pooling.update(
            prompt_batch=64,
            responses=3,
            maximum_new_tokens=128,
            reduction="one FP32 reduction over the whole group",
        )
    signature = identity(
        dict(recipe=recipe, inputs=inputs, model=model_identity, pooling=pooling)
    )
    result = dict(
        state="completed",
        identity=signature,
        pooling=pooling,
        files={},
        classification={},
    )

    def store(name, rows, **metadata):
        path = folder / (name + ".pt")
        if path.is_file():
            saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
            if saved.get("identity") != signature:
                raise ValueError(
                    "Feature output belongs to another model or recipe: " + str(path)
                )
            value = binding(path)
            result["files"][name] = value
            return value
        if callable(rows):
            rows = rows()
        if rows is None:
            raise ValueError("Missing feature rows: " + name)
        write_tensor(path, dict(rows=rows, identity=signature, **metadata))
        value = binding(path)
        result["files"][name] = value
        return value

    def grouped(groups):
        return torch.cat(
            [
                grouped_rows(encoder, groups[start : start + 2048], batch)
                for start in range(0, len(groups), 2048)
            ]
        )

    def images(name, paths):
        nonlocal vision
        if name in shared:
            value = shared[name]
            checked_path(value, root)
            result["files"][name] = value
            return value
        if (folder / (name + ".pt")).is_file():
            return store(name, None)
        if vision is None:
            vision = vision_encoder(
                "dinov2_vit-b14@224_mean", dtype, torch.device(device)
            )
        return store(name, image_features(paths, vision, device, image_batch, dtype))

    if tasks & {"coco", "alignment"}:
        for split in ("train", "val") if "coco" in tasks else ("train",):
            rows = coco_rows(
                inputs["captions_" + split + "2014"],
                inputs["coco_" + split + "_images"],
                root,
            )
            expected = 82783 if split == "train" else 40504
            if len(rows["photo_ids"]) != expected:
                raise ValueError("Official COCO " + split + " roster changed")
            image_value = images("coco-" + split + "-vision", rows["images"])
            text_value = store(
                "coco-" + split + "-text",
                lambda: grouped(rows["references"]),
                photo_ids=rows["photo_ids"],
            )
            if split == "train" and inputs.get("data_plan"):
                from worldrep.data.records import load_training_plan

                plan = load_training_plan(inputs["data_plan"], root)
                excluded = set(plan["forbidden_external_ids"]) | {
                    row["image_id"] for row in plan["internal64"]
                }
                selected = [
                    i for i, key in enumerate(rows["photo_ids"]) if key not in excluded
                ]
                if len(selected) != 80671:
                    raise ValueError(
                        "109M fit excludes the fixed 2112 development scenes"
                    )
                image_value = store(
                    "coco-fit-vision", load_rows(image_value, root)[selected]
                )
                text_value = store(
                    "coco-fit-text", load_rows(text_value, root)[selected]
                )
            result["alignment" if split == "train" else "coco"] = dict(
                vision=image_value, text=text_value
            )
    if "classification" in tasks:
        if inputs.get("rosetta_raw"):
            import os

            os.environ["UNPAIRED_ROSETTA_RAW"] = str(
                checked_path(inputs["rosetta_raw"], root)
            )
        for name in ("CIFAR-10", "CIFAR-100", "ImageNet-100"):
            raw = datasets.classification_dataset(name)
            key = name.lower()
            image_value = images(key + "-vision", raw.images)
            prompts = raw.class_texts
            result["classification"][name] = dict(
                vision=image_value,
                text=store(
                    key + "-text",
                    lambda: classification_text_rows(
                        encoder, prompts, recipe.get("kind"), batch
                    ),
                ),
                labels=store(key + "-labels", torch.tensor(raw.labels)),
            )
    protocol = read_json(files("worldrep.data").joinpath("partitions.json"))
    if "flickr" in tasks:
        manifest = read_bound(inputs["manifest"], root)
        categories = {
            row["category"]: ALIASES[row["category"]] for row in manifest["text"]
        }
        for split, selected in (
            ("test", None),
            ("val", protocol["flickr_validation256"]),
        ):
            rows = flickr_rows(
                inputs["flickr_annotations"],
                inputs["flickr_images"],
                root,
                split,
                selected,
            )
            name = "flickr-" + split
            image_value = images(name + "-vision", rows["images"])
            text_value = store(name + "-text", lambda: grouped(rows["references"]))
            references = {key: rows[key] for key in ("photo_ids", "references")}
            references["image_paths"] = [str(path.resolve()) for path in rows["images"]]
            write_json(folder / (name + "-references.json"), references)
            result[name] = dict(
                vision=image_value,
                text=text_value,
                references=binding(folder / (name + "-references.json")),
                photo_ids=rows["photo_ids"],
            )
            if split == "test":
                shared_ids = known_overlaps(
                    checked_path(inputs["captions_train2014"], root),
                    set(rows["photo_ids"]),
                    re.compile(
                        r"(?:staticflickr\.com|flickr\.com)/(?:[^/]+/)*?(\d{5,})_[0-9a-f]+"
                    ),
                )
                groups = evaluation_groups(
                    rows["photo_ids"], rows["references"], shared_ids, categories
                )
                write_json(folder / "flickr-test-groups.json", groups)
                result[name]["groups"] = groups
                indices = groups["without_known_coco_train_overlap"]
                clean = dict(
                    photo_ids=[rows["photo_ids"][i] for i in indices],
                    references=[rows["references"][i] for i in indices],
                    image_paths=[str(rows["images"][i].resolve()) for i in indices],
                )
                write_json(folder / "flickr-clean-references.json", clean)
                result["caption-test"] = dict(
                    vision=store(
                        "flickr-clean-vision", load_rows(image_value, root)[indices]
                    ),
                    references=binding(folder / "flickr-clean-references.json"),
                )
    if "caption" in tasks:
        rows = flickr_rows(
            inputs["flickr_annotations"], inputs["flickr_images"], root, "train"
        )
        texts = [text.strip() for group in rows["references"] for text in group]
        if len(texts) != 145000:
            raise ValueError(
                "The published caption recipe requires 145000 training captions"
            )
        tok = tokenizer()
        tokens = tok(
            texts,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        ).input_ids

        def caption_latents():
            if recipe.get("kind") != "qwen":
                return encode_rows(encoder, texts, batch, normalize=True)
            unique = list(dict.fromkeys(texts))
            values = encode_rows(encoder, unique, batch, normalize=True)
            lookup = {text: index for index, text in enumerate(unique)}
            return values[[lookup[text] for text in texts]]

        result["caption"] = dict(
            tokens=store("caption-tokens", tokens),
            latents=store("caption-latents", caption_latents),
        )
    write_json(folder / "summary.json", result)
    return result


def encode_text(task, root, recipe, inputs, output, device, pf, provenance):
    """Encode configured texts or compare them with fixed reference features."""
    from worldrep.models.encoders import build_encoder
    from worldrep.models.encoders import encode_rows
    from worldrep.models.encoders import grouped_rows
    from worldrep.models.encoders import verify_feature_agreement
    from worldrep.models.encoders import checkpoint_location
    from worldrep.data.records import read_bound
    from worldrep.data.records import checked_path
    from worldrep.common.io import write_result
    from worldrep.common.runtime import binding

    texts = read_bound(inputs["texts"], root)
    encoder = build_encoder(
        recipe["kind"],
        checkpoint_location(recipe["kind"], inputs["checkpoint"], root),
        device or recipe.get("device", "cpu"),
        recipe.get("batch_size", 128),
    )
    values = (
        grouped_rows(encoder, texts, recipe.get("batch_size", 128))
        if recipe.get("grouped", False)
        else encode_rows(
            encoder,
            texts,
            recipe.get("batch_size", 128),
            recipe.get("normalize", False),
        )
    )
    if task == "verify-features":
        if inputs["reference"] == "pinned-author-encoder":
            if recipe["kind"] not in ("jepa", "ntp") or recipe.get("grouped", False):
                raise ValueError(
                    "Author raw-encoder parity requires ungrouped native text"
                )
            reference = pf.features.embed_texts(
                str(checked_path(inputs["checkpoint"], root)),
                texts,
                batch_size=recipe.get("batch_size", 128),
            )
        else:
            reference = load_tensor(
                inputs["reference"], root, inputs.get("reference_key")
            )
        result = dict(
            state="completed",
            parity=verify_feature_agreement(
                values, reference, recipe.get("minimum_mean_cosine", 0.999)
            ),
            source=provenance,
        )
        write_result(output, result)
        return result
    write_tensor(output, values)
    return dict(
        state="completed",
        features=binding(output),
        rows=len(values),
        source=provenance,
    )


def coco_text_inputs(root, recipe, inputs, output, device, pf):
    """Build text features when the task inputs specify an encoder."""
    if not inputs.get("text"):
        from worldrep.models.encoders import build_encoder
        from worldrep.models.encoders import grouped_rows
        from worldrep.models.encoders import checkpoint_location
        from worldrep.data.records import coco_groups
        from worldrep.common.paths import PROJECT_ROOT
        from worldrep.common.runtime import binding

        kind = recipe.get("kind", "jepa")
        encoder = build_encoder(
            kind,
            checkpoint_location(kind, inputs["checkpoint"], root),
            device or "cpu",
            recipe.get("batch_size", 64),
        )
        feature_dir = output / "features"
        feature_dir.mkdir(parents=True, exist_ok=True)
        annotation = inputs.get("captions_val2014")
        if annotation is None:
            annotation = read_json(PROJECT_ROOT / "configs/external/features.json")[
                "inputs"
            ]["captions_val2014"]
            data_root = Path(
                os.environ.get("WORLDREP_DATA_ROOT", Path(root) / "datasets")
            )
            annotation["path"] = str(
                data_root / Path(annotation["path"]).relative_to("datasets")
            )
        captions = coco_groups(annotation, root)["references"]
        path = feature_dir / "coco-val.pt"
        write_tensor(path, grouped_rows(encoder, captions, recipe.get("batch_size", 64)))
        inputs = dict(
            inputs,
            text=binding(path),
            classification={
                name: dict(row) for name, row in inputs["classification"].items()
            },
        )
        for name, texts in pf.prompts().items():
            group_size = 1 if name == "ImageNet-100" else 18
            if not texts or len(texts) % group_size:
                raise ValueError("Class prompt groups changed for " + name)
            prompt_groups = [
                texts[start : start + group_size]
                for start in range(0, len(texts), group_size)
            ]
            values = classification_text_rows(
                encoder, prompt_groups, kind, recipe.get("batch_size", 64)
            )
            path = feature_dir / (name + ".pt")
            write_tensor(path, values)
            inputs["classification"][name]["text"] = binding(path)
    return inputs


def flickr_text_inputs(root, recipe, inputs, output, device):
    """Build text features when the task inputs specify an encoder."""
    if not inputs.get("text"):
        from worldrep.models.encoders import build_encoder
        from worldrep.models.encoders import grouped_rows
        from worldrep.models.encoders import checkpoint_location
        from worldrep.data.records import flickr_captions
        from worldrep.common.runtime import binding

        refs = flickr_captions(
            inputs["annotations"],
            root,
            split="test",
            photo_ids=inputs["photo_ids"],
        )
        kind = recipe.get("kind", "jepa")
        encoder = build_encoder(
            kind,
            checkpoint_location(kind, inputs["checkpoint"], root),
            device or "cpu",
            recipe.get("batch_size", 128),
        )
        path = output / "text.pt"
        write_tensor(
            path,
            grouped_rows(encoder, refs["references"], recipe.get("batch_size", 128)),
        )
        inputs = dict(inputs, text=binding(path))
    return inputs


def wit_layers(root, recipe, inputs, output, device):
    """Extract or load the fixed WIT layer features and their file bindings."""
    from prh import data, features
    from worldrep.data.records import checked_path
    from worldrep.common.runtime import binding
    from worldrep.models.encoders import checkpoint_location
    from worldrep.models.encoders import qwen_wit_layers

    folder = output.with_suffix("") if output.suffix == ".json" else output
    folder.mkdir(parents=True, exist_ok=True)
    qwen = recipe.get("kind") == "qwen"
    if qwen:
        recipe.setdefault("text_layers", 37)
        recipe.setdefault("text_width", 4096)
    rows = None
    if not inputs.get("vision_layers") or not inputs.get("text_layers"):
        rows = data.wit1024()
    if inputs.get("vision_layers"):
        vision = load_tensor(inputs["vision_layers"], root, inputs.get("vision_key"))
        vision_binding = inputs["vision_layers"]
    else:
        vision = features.embed_images(
            "dinov2",
            rows["image"],
            layers=True,
            batch_size=recipe.get("image_batch", 8),
        )
        write_tensor(folder / "vision-layers.pt", vision)
        vision_binding = binding(folder / "vision-layers.pt")
    if inputs.get("text_layers"):
        text = load_tensor(inputs["text_layers"], root, inputs.get("text_key"))
        text_binding = inputs["text_layers"]
    else:
        texts = [row[0] for row in rows["text"]]
        if qwen:
            text = qwen_wit_layers(
                features,
                checkpoint_location("qwen", inputs["checkpoint"], root),
                texts,
                batch_size=recipe.get("inference_batch", 32),
                device=device,
            )
        else:
            text = features.embed_texts(
                str(checked_path(inputs["checkpoint"], root)),
                texts,
                layers=True,
                batch_size=recipe.get("text_batch", 64),
            )
        write_tensor(folder / "text-layers.pt", text)
        text_binding = binding(folder / "text-layers.pt")
    for key, layers in (("vision", vision), ("text", text)):
        count = recipe.get(key + "_layers")
        width = recipe.get(key + "_width")
        pairs = recipe.get("pairs", 1024)
        if count is not None and len(layers) != count:
            raise ValueError("WIT " + key + " layer count changed")
        if any(
            layer.ndim != 2
            or len(layer) != pairs
            or (width is not None and layer.shape[1] != width)
            for layer in layers
        ):
            raise ValueError("WIT " + key + " feature dimensions changed")
    return vision, text, vision_binding, text_binding, qwen
