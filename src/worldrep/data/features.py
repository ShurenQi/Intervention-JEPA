"""Frozen feature tensors, ordered shards and photo-aligned rows."""

from pathlib import Path


def load_tensor(value, root, key=None):
    import torch
    from worldrep.data.records import checked_path

    value = torch.load(
        checked_path(value, root), map_location="cpu", weights_only=True, mmap=True
    )
    return value[key] if key else value


def load_rows(value, root=None, key="rows"):
    import torch
    from worldrep.data.records import checked_path
    from worldrep.data.records import read_bound

    if isinstance(value, list):
        return torch.cat([load_rows(x, root, key) for x in value])
    if isinstance(value, dict) and value.get("kind") == "qwen_unique_shards":
        return unique_latents(value, root)
    if isinstance(value, dict) and "files" in value:
        manifest = value
    elif str(value.get("path", "") if isinstance(value, dict) else value).endswith(
        ".json"
    ):
        manifest = read_bound(value, root)
    else:
        loaded = torch.load(
            checked_path(value, root), map_location="cpu", weights_only=True, mmap=True
        )
        return loaded[key] if isinstance(loaded, dict) else loaded
    chunks = []
    next_start = 0
    for item in manifest["files"]:
        saved = torch.load(
            checked_path(item, root), map_location="cpu", weights_only=True, mmap=True
        )
        if saved.get("start", next_start) != next_start:
            raise ValueError("Feature shard ordering changed")
        shard_rows = saved[key]
        chunks.append(shard_rows)
        next_start += len(shard_rows)
    result = torch.cat(chunks)
    if manifest.get("rows", len(result)) != len(result):
        raise ValueError("Feature manifest row count changed")
    return result


def unique_latents(spec, root=None):
    import torch
    import hashlib
    from worldrep.data.records import checked_path
    from worldrep.data.records import read_bound
    from worldrep.data.records import flickr_captions
    from worldrep.common.io import identity

    roster = flickr_captions(
        spec["annotations"], root, exclude_ids=spec.get("exclude_ids", [])
    )
    corpus = [text.strip() for group in roster["references"] for text in group]
    unique = list(dict.fromkeys(corpus))
    manifest = read_bound(spec["manifest"], root)
    body = {key: value for key, value in manifest.items() if key != "identity"}
    if (
        manifest["identity"] != identity(body)
        or body["corpus_sha256"] != identity(corpus)
        or body["unique_sha256"] != identity(unique)
    ):
        raise ValueError("Qwen latents belong to another ordered caption corpus")
    chunks = []
    for start in range(0, len(unique), body["shard_size"]):
        stop = min(start + body["shard_size"], len(unique))
        path = checked_path(str(Path(spec["folder"]) / f"rows-{start:06d}.pt"), root)
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        rows = saved["rows"]
        if (
            saved.get("identity") != manifest["identity"]
            or (saved["start"], saved["stop"]) != (start, stop)
            or rows.shape != (stop - start, 4096)
            or rows.dtype != torch.float32
            or not torch.isfinite(rows).all()
            or not torch.allclose(
                rows.norm(dim=1), torch.ones(len(rows)), rtol=0, atol=1e-5
            )
        ):
            raise ValueError("Invalid frozen Qwen latent shard")
        if (
            saved["rows_sha256"]
            != hashlib.sha256(rows.contiguous().numpy().tobytes()).hexdigest()
        ):
            raise ValueError("Qwen latent shard bytes changed")
        chunks.append(rows)
    by_text = {text: index for index, text in enumerate(unique)}
    return torch.cat(chunks)[[by_text[text] for text in corpus]]


def feature_rows(value, root=None):
    from worldrep.data.records import checked_path
    from unpaired_rosetta.embeddings import reduce_texts
    import torch

    saved = torch.load(
        checked_path(value, root), map_location="cpu", weights_only=True, mmap=True
    )
    selector = value.get("tensor_key", []) if isinstance(value, dict) else []
    for key in selector.split("/") if isinstance(selector, str) else selector:
        saved = saved[key]
    saved = saved["rows"] if isinstance(saved, dict) else saved
    group_size = value.get("caption_group_size") if isinstance(value, dict) else None
    if group_size:
        if saved.ndim != 2 or len(saved) % group_size:
            raise ValueError("Caption group shape changed")
        saved = saved.reshape(-1, group_size, saved.shape[-1])
    return reduce_texts(saved).float()


def vision_rows(value, photo_ids, root=None):
    import torch
    from worldrep.data.records import checked_path
    from unpaired_rosetta.embeddings import reduce_texts

    raw = torch.load(
        checked_path(value, root), map_location="cpu", weights_only=True, mmap=True
    )
    lookup = {photo: i for i, photo in enumerate(raw["binding"]["photo_ids"])}
    return reduce_texts(raw["rows"][[lookup[photo] for photo in photo_ids]]).float()
