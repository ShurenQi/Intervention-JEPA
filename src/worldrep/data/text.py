"""Caption views and matched color-word interventions."""

import re
import torch

COLORS = ("red", "blue")
WORD = re.compile(r"\b(?:red|blue)\b", re.IGNORECASE)


def tokenize(tokenizer, texts):
    return [
        torch.tensor(token_ids, dtype=torch.long)
        for token_ids in tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    ]


def frame_tokens(view, ids):
    return torch.stack([view({"text": x})["text"] for x in ids])


def training_views(groups, transforms):
    return [
        torch.stack([view({"text": group})["text"] for group in groups])
        for view in transforms
    ]


def verify_word_edit(source, target, color, *, target_color=None, colors=COLORS):
    """Validate that a caption pair changes exactly the declared color word."""
    colors = tuple(colors)
    if color not in colors:
        raise ValueError("Invalid source color")
    if target_color is None:
        if len(colors) != 2:
            raise ValueError("Declare the target color for a larger vocabulary")
        target_color = colors[1 - colors.index(color)]
    if target_color not in colors or target_color == color:
        raise ValueError("Require a distinct declared target color")
    other = target_color
    words = WORD if colors == COLORS else re.compile(
        r"\b(?:" + "|".join(re.escape(word) for word in colors) + r")\b", re.IGNORECASE
    )
    positions = []
    for match in words.finditer(source):
        begin, end = match.span()
        stop = begin + len(other)
        if (
            match.group().lower() == color
            and target[begin:stop].lower() == other
            and source[:begin] == target[:begin]
            and source[end:] == target[stop:]
        ):
            positions.append((begin, end))
    if len(positions) != 1:
        raise ValueError(
            "Require precisely one declared color edit in the original caption"
        )
    return positions[0]


def prepare_pairs(rows, tokenizer, view, categories, max_len, *, color_vocabulary=COLORS):
    """Construct source and intervened token rows for the same scene.

    Only pairs whose declared color edit survives truncation as one changed
    WordPiece are retained. Object categories and image identities stay fixed."""
    records = list(rows)
    image_keys = [record["image_id"] for record in records]
    if len(image_keys) != len(set(image_keys)):
        raise ValueError("Text intervention partition has duplicate original images")
    vocabulary = tuple(color_vocabulary)
    if len(vocabulary) < 2 or len(set(vocabulary)) != len(vocabulary):
        raise ValueError("Require distinct color words")
    colors = tokenize(tokenizer, vocabulary)
    if any(len(tokens) != 1 for tokens in colors) or len({int(tokens[0]) for tokens in colors}) != len(colors):
        raise ValueError(
            "The pinned tokenizer must distinguish each color by one token"
        )
    color_ids = [int(source_tokens[0]) for source_tokens in colors]
    source, target, category, color, target_color, image_ids = [], [], [], [], [], []
    explicit_targets = vocabulary != COLORS or any("target_color" in row for row in records)
    skipped = []
    for start in range(0, len(records), 256):
        chunk = records[start : start + 256]
        for record in chunk:
            verify_word_edit(record["source"], record["target"], record["color"],
                             target_color=record.get("target_color"), colors=vocabulary)
        source_tokens = tokenize(tokenizer, [record["source"] for record in chunk])
        target_tokens = tokenize(tokenizer, [record["target"] for record in chunk])
        for record, source_ids, target_ids in zip(
            chunk, source_tokens, target_tokens, strict=True
        ):
            color_index = vocabulary.index(record["color"])
            target_index = (
                vocabulary.index(record["target_color"])
                if "target_color" in record else 1 - color_index
            )
            source_ids, target_ids = (
                source_ids[: max_len - 2],
                target_ids[: max_len - 2],
            )
            changed_positions = (
                (source_ids != target_ids).nonzero().flatten()
                if source_ids.shape == target_ids.shape
                else source_ids.new_empty(0)
            )
            if (
                len(changed_positions) != 1
                or int(source_ids[changed_positions[0]]) != color_ids[color_index]
                or int(target_ids[changed_positions[0]]) != color_ids[target_index]
            ):
                skipped.append(record["image_id"])
                continue
            source.append(source_ids)
            target.append(target_ids)
            category.append(categories[record["category"]])
            color.append(color_index)
            target_color.append(target_index)
            image_ids.append(record["image_id"])
    if min(color.count(i) for i in (0, 1)) < 4:
        raise ValueError(
            "Require at least four valid text pairs in each direction per partition"
        )

    with torch.random.fork_rng(devices=[]):
        source_tokens, target_tokens = frame_tokens(view, source), frame_tokens(
            view, target
        )
    if not torch.all((source_tokens != target_tokens).sum(1) == 1):
        raise ValueError("The pinned full-caption view changed non-intervened tokens")
    result = dict(
        source=source_tokens,
        target=target_tokens,
        category=torch.tensor(category),
        color=torch.tensor(color),
        ids=image_ids,
        skipped=skipped,
    )
    if explicit_targets:
        result["target_color"] = torch.tensor(target_color)
    return result


def natural_tokens(rows, tokenizer, excluded):
    """Group natural caption tokens by scene after applying the exclusion set."""
    rows = [row for row in rows if row["image_id"] not in excluded]
    image_ids = [record["image_id"] for record in rows]
    if (
        len(image_ids) != len(set(image_ids))
        or not rows
        or any(not record["captions"] for record in rows)
    ):
        raise ValueError(
            "Natural replay needs unique worlds with original COCO captions"
        )
    groups = []
    for start in range(0, len(rows), 512):
        chunk = rows[start : start + 512]
        tokens = tokenize(
            tokenizer, [caption for row in chunk for caption in row["captions"]]
        )
        cursor = 0
        for row in chunk:
            stop = cursor + len(row["captions"])
            groups.append(tokens[cursor:stop])
            cursor = stop
    return groups
