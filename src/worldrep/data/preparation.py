"""COCO scene partitions and matched color-word interventions."""

from collections import Counter, defaultdict
from pathlib import Path
import re
import unicodedata
from worldrep.common.io import identity
from worldrep.common.io import read_json
from worldrep.common.io import write_json
from worldrep.data.records import checked_path
from worldrep.common.runtime import binding
from worldrep.models.identity import tokenizer as load_tokenizer

COLORS = ("red", "blue")
POOL_SEED = 734796314

ALIASES = {
    "airplane": ("airplane", "aeroplane", "plane"),
    "backpack": ("backpack", "rucksack"),
    "bench": ("bench",),
    "bicycle": ("bicycle",),
    "boat": ("boat",),
    "bottle": ("bottle",),
    "bowl": ("bowl",),
    "bus": ("bus", "coach bus"),
    "car": ("car", "automobile"),
    "chair": ("chair",),
    "couch": ("couch", "sofa"),
    "cup": ("cup", "mug"),
    "frisbee": ("frisbee", "flying disc"),
    "handbag": ("handbag", "purse"),
    "motorcycle": ("motorcycle", "motorbike"),
    "suitcase": ("suitcase",),
    "tie": ("tie", "necktie"),
    "train": ("train car", "train", "locomotive"),
    "truck": ("truck",),
    "umbrella": ("umbrella",),
    "vase": ("vase",),
}
CATEGORY_BY_ALIAS = {
    alias: category for category, aliases in ALIASES.items() for alias in aliases
}
COLOR_WORD = re.compile(r"\b(?:red|blue)\b", re.IGNORECASE)
GROUNDED = re.compile(
    r"\b(?P<color>red|blue)[ \t]+(?P<entity>"
    + "|".join(
        re.escape(name) for name in sorted(CATEGORY_BY_ALIAS, key=len, reverse=True)
    )
    + r")\b",
    re.IGNORECASE,
)
COMPOUND = re.compile(
    r"^\s*(?:[-/]|(?:bag|company|driver|door|frame|handle|holder|lane|logo|"
    r"passenger|rack|seat|shelter|sign|station|stop|ticket|toy|wheel|window)\b)",
    re.IGNORECASE,
)


def _opposite(color):
    return COLORS[1 - COLORS.index(color)]


def _color_word_like(word, replacement):
    if word == word.lower():
        return replacement
    if word == word.capitalize():
        return replacement.capitalize()
    if word == word.upper():
        return replacement.upper()
    return None


def grounded_edit(caption):
    """Return category, source color and edited caption for an unambiguous color edit."""
    color_matches = list(COLOR_WORD.finditer(caption))
    match = GROUNDED.search(caption)
    if (
        len(color_matches) != 1
        or match is None
        or match.span("color") != color_matches[0].span()
        or COMPOUND.match(caption[match.end() :])
    ):
        return None
    word = match["color"]
    source_color = word.lower()
    replacement = _color_word_like(word, _opposite(source_color))
    if replacement is None:
        return None
    start, end = match.span("color")
    return (
        CATEGORY_BY_ALIAS[match["entity"].lower()],
        source_color,
        caption[:start] + replacement + caption[end:],
    )


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def relation_support(calibration, update):
    """Keep calibration pairs first, then one representative per unordered text pair."""
    seen = set()
    result = []
    for row in [*calibration, *update]:
        key = tuple(sorted(normalize(row[side]) for side in ("source", "target")))
        if key not in seen:
            result.append(row)
            seen.add(key)
    return result


def reconstruct(roster, annotation):
    """Resolve scene and caption IDs, then construct the declared color-word edit."""
    captions = {int(row["id"]): row for row in annotation["annotations"]}
    result = []
    for item in roster:
        caption = captions[item["caption_id"]]
        if int(caption["image_id"]) != item["image_id"]:
            raise ValueError("Caption and scene IDs disagree")
        edit = grounded_edit(caption["caption"])
        if edit is None or edit[:2] != (item["category"], item["color"]):
            raise ValueError("Published caption edit changed")
        result.append(
            dict(item, pool="text", source=caption["caption"], target=edit[2])
        )
    if len({row["image_id"] for row in result}) != len(result):
        raise ValueError("Repeated scene in a partition")
    return result


def audit_tokens(partitions, tokenizer):
    """Verify one-token color edits and disjoint token pairs across scene partitions."""
    colors = [
        tokenizer(color_index, add_special_tokens=False)["input_ids"]
        for color_index in COLORS
    ]
    if any(len(value) != 1 for value in colors) or colors[0] == colors[1]:
        raise ValueError("Pinned color tokens changed")
    groups = defaultdict(set)
    for role, rows in partitions.items():
        for row in rows:
            source_ids, target_ids = (
                tokenizer(row[side], add_special_tokens=False)["input_ids"][:62]
                for side in ("source", "target")
            )
            differences = [
                i
                for i, (source_token, target_token) in enumerate(
                    zip(source_ids, target_ids)
                )
                if source_token != target_token
            ]
            color_index = COLORS.index(row["color"])
            if (
                len(source_ids) != len(target_ids)
                or len(differences) != 1
                or source_ids[differences[0]] != colors[color_index][0]
                or target_ids[differences[0]] != colors[1 - color_index][0]
            ):
                raise ValueError(
                    "Color edit does not survive the 64-token caption view"
                )
            groups[tuple(sorted((tuple(source_ids), tuple(target_ids))))].add(role)
    if any("internal64" in roles and len(roles) > 1 for roles in groups.values()):
        raise ValueError("Diagnostic token pair overlaps training or relation fitting")
    return dict(
        completed=True,
        max_len=64,
        color_tokens=colors,
        one_token_edit_failures=[],
        internal64_training_token_pair_overlap=[],
    )


def prepare(root, recipe, inputs, output):
    """Construct training inputs for both model scales from COCO annotations."""
    import torch

    annotation_path = checked_path(inputs["captions_train2014"], root)
    annotation = read_json(annotation_path)
    ordered = sorted(int(row["id"]) for row in annotation["images"])
    if len(ordered) != len(set(ordered)) or len(ordered) != 82783:
        raise ValueError("Expected the official 82783 COCO train2014 scenes")
    partition_path = Path(
        recipe.get("partitions", Path(__file__).with_name("partitions.json"))
    )
    if not partition_path.is_absolute():
        partition_path = Path(root) / partition_path
    protocol = read_json(partition_path)
    roles = ("coverage198", "coverage396", "calibration58", "holdout58", "internal64")
    rows = {role: reconstruct(protocol[role], annotation) for role in roles}
    if tuple(len(rows[role]) for role in roles) != (198, 396, 58, 58, 64):
        raise ValueError("Published partition sizes changed")
    original, expanded, calibration, holdout, internal = (rows[role] for role in roles)
    original_ids = {row["image_id"] for row in original}
    if not original_ids <= {row["image_id"] for row in expanded}:
        raise ValueError("396-scene pool must retain the original 198 scenes")
    for pool in (original, expanded):
        strata = Counter((row["category"], row["color"]) for row in pool)
        if any(
            strata[category, "red"] != strata[category, "blue"]
            for category, _ in strata
        ):
            raise ValueError("Unbalanced intervention directions")
    protected = {int(value) for value in protocol["external2048"]} | {
        row["image_id"] for row in internal
    }
    if len(protected) != 2112 or protected & {
        row["image_id"] for row in expanded + calibration + holdout
    }:
        raise ValueError("Development scenes overlap training or relation fitting")
    index = torch.randperm(
        len(ordered), generator=torch.Generator().manual_seed(POOL_SEED)
    ).tolist()
    mid = len(ordered) // 2
    pools = {
        name: sorted(ordered[i] for i in part)
        for name, part in zip(("visual", "text"), (index[:mid], index[mid:]))
    }
    blocked = {row["image_id"] for row in calibration + holdout}
    natural = sorted(set(pools["text"]) - blocked)
    natural109 = sorted(set(natural) - protected)
    if (len(natural), len(natural109)) != (41276, 41267):
        raise ValueError("Natural replay exclusion roster changed")
    tokenizer = load_tokenizer(inputs.get("tokenizer", "bert-base-uncased"))
    token_audit = audit_tokens(rows, tokenizer)
    captions = defaultdict(list)
    for row in annotation["annotations"]:
        captions[int(row["image_id"])].append(row["caption"])
    if set(captions) != set(ordered):
        raise ValueError("Incomplete public COCO captions")
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(
        format="worldrep-coco-interventions-v1",
        binding=dict(
            pool_seed=POOL_SEED,
            partitions=binding(partition_path),
            assets=dict(captions_train2014=binding(annotation_path)),
        ),
        pool_ids=pools,
        text=[
            *(dict(row, partition="update") for row in original),
            *(dict(row, partition="calibration") for row in calibration),
            *(dict(row, partition="holdout") for row in holdout),
        ],
    )
    manifest["identity"] = identity(manifest, ensure_ascii=False)
    write_json(folder / "manifest.json", manifest)
    plan = dict(
        format="worldrep-text109-data-v1",
        state="prepared",
        manifest=binding(folder / "manifest.json"),
        coverage={"198": original, "396": expanded},
        calibration=calibration,
        holdout=holdout,
        internal64=internal,
        natural=dict(image_ids=natural109),
        natural_excluded_image_ids=sorted(protected),
        forbidden_external_ids=protocol["external2048"],
        R_support={
            "cal58": calibration,
            "update198_plus_cal_dedup": relation_support(calibration, original),
            "update396_plus_cal_dedup": relation_support(calibration, expanded),
        },
        audits=dict(
            captions=dict(completed=True, natural_groups=len(natural109)),
            tokens=token_audit,
        ),
        full_runtime_checks=dict(
            completed=True, captions_completed=True, tokens_completed=True
        ),
    )
    plan["identity"] = identity(plan, ensure_ascii=False)
    write_json(folder / "text109.json", plan)
    coverage = dict(
        rows=reconstruct(protocol["coverage_scenes"], annotation),
        coverage=protocol["coverage_budgets"],
        natural_replay_expanded=False,
        role="Coverage intervention pools; natural replay remains the original text half",
    )
    if {row["image_id"] for row in coverage["rows"]} & blocked:
        raise ValueError("Coverage scenes overlap calibration or holdout")
    for budget, ids in coverage["coverage"].items():
        if (
            len(ids) != int(budget)
            or len(set(ids)) != len(ids)
            or not set(ids) <= {row["image_id"] for row in coverage["rows"]}
        ):
            raise ValueError("Invalid coverage budget")
    coverage["identity"] = identity(coverage, ensure_ascii=False)
    write_json(folder / "coverage.json", coverage)
    result = dict(
        state="completed",
        manifest=binding(folder / "manifest.json"),
        data_plan=binding(folder / "text109.json"),
        coverage=binding(folder / "coverage.json"),
        categories={
            category: list(ALIASES[category])
            for category in sorted({row["category"] for row in original})
        },
        natural_groups={"33M": len(natural), "109M": len(natural109)},
    )
    write_json(folder / "summary.json", result)
    return result
