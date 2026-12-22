"""Text JEPA post-training at the 33M and 109M scales."""

from pathlib import Path
from worldrep.common.runtime import binding
import math
import random
import time
from worldrep.experiments.external import runtime
from worldrep.common.io import identity, write_json, write_tensor
from worldrep.models import text
from worldrep.methods.text.forward import paired_forward_mode
from worldrep.methods.text.losses import first_order_loss, outcome_loss
from worldrep.methods.baselines import lejepa
from worldrep.methods.intervention import orthogonal_relation
from worldrep.data import text as text_data
from worldrep.data import records as data
import torch


def fit_relation(model, rows, device):
    """Estimate the orthogonal color-intervention relation from fixed calibration pairs."""
    source = text.encode_tokens(model, rows["source"], device, 128)
    target = text.encode_tokens(model, rows["target"], device, 128)
    relation = orthogonal_relation(source, target)
    error = float((relation.T @ relation - torch.eye(len(relation))).abs().max())
    if not math.isfinite(error) or error > 1e-4:
        raise ValueError("Text relation fit left the orthogonal operator family")
    return relation.to(device), error


def warm_head(head, model, pairs, device, seed, warm_steps=200, warm_lr=0.01, *, color_count=2):
    """Fit a category/color readout on source states from the supplied scene pool."""
    x = text.encode_tokens(model, pairs["source"], device, 128).to(device)
    category, color = (pairs[k].to(device) for k in ("category", "color"))
    optimizer = torch.optim.AdamW(head.parameters(), lr=warm_lr)
    rng = torch.Generator().manual_seed(seed)
    strata = tuple((color.cpu() == i).nonzero().flatten() for i in (0, 1))
    for _ in range(warm_steps):
        pick = torch.cat(
            [group[torch.randint(len(group), (64,), generator=rng)] for group in strata]
        )
        pick = pick.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = outcome_loss(head(x[pick]), category[pick], color[pick], color_count=color_count)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite warm text readout loss")
        loss.backward()
        optimizer.step()


def draw(context, recipe):
    """Sample the prescribed scene strata and three natural-caption replay groups."""
    update = context["pairs"]["update"]
    base = update if recipe["protocol"] == "redblue33" else context["pairs"]["base"]
    rng = context["rng"]
    strata = tuple(torch.where(base["color"] == c)[0].tolist() for c in (0, 1))
    # Advance the shared RNG with base pairs before drawing natural replay.
    base_pair_indices = [
        i for group in strata for i in rng.choices(group, k=recipe["pair_count"] // 2)
    ]
    rng.shuffle(base_pair_indices)
    if recipe["protocol"] == "redblue33":
        pair_indices = base_pair_indices
    else:
        pools = {
            (c, k): torch.where((update["color"] == c) & (update["category"] == k))[
                0
            ].tolist()
            for c in (0, 1)
            for k in range(len(context["categories"]))
        }
        probabilities = [
            float((base["category"] == k).sum()) / 198
            for k in range(len(context["categories"]))
        ]
        requested = [
            (c, k)
            for c in (0, 1)
            for k in context["category_rng"].choices(
                range(len(probabilities)), weights=probabilities, k=16
            )
        ]
        context["category_rng"].shuffle(requested)
        pair_indices = []
        for key in requested:
            if not pools[key]:
                raise ValueError("Coverage lost category/color stratum")
            pair_indices.append(context["pool_rng"].choice(pools[key]))
    return pair_indices, [rng.choices(context["natural"], k=n) for n in (64, 32, 32)]


def warm(context, recipe):
    if recipe["arm"] == "zero":
        return
    if recipe["warm_mode"] == "source":
        warm_head(
            context["head"],
            context["model"],
            context["pairs"]["update"],
            context["device"],
            recipe["seed"],
            recipe["warm_steps"],
            recipe["warm_lr"],
            color_count=len(recipe.get("color_vocabulary", text_data.COLORS)),
        )
        return
    update = context["pairs"]["update"]
    device = context["device"]
    source_features = text.encode_tokens(
        context["model"], update["source"], device, 128
    ).to(device)
    target_features = text.encode_tokens(
        context["model"], update["target"], device, 128
    ).to(device)
    category = update["category"].to(device)
    color = update["color"].to(device)
    strata = [(update["color"] == c).nonzero().flatten() for c in (0, 1)]
    generator = torch.Generator().manual_seed(recipe["seed"])
    optimizer = torch.optim.AdamW(context["head"].parameters(), lr=recipe["warm_lr"])
    for _ in range(recipe["warm_steps"]):
        source_indices = torch.cat(
            [
                group[torch.randint(len(group), (32,), generator=generator)]
                for group in strata
            ]
        ).to(device)
        target_indices = torch.cat(
            [
                group[torch.randint(len(group), (32,), generator=generator)]
                for group in strata
            ]
        ).to(device)
        optimizer.zero_grad(set_to_none=True)
        features = torch.cat(
            [source_features[source_indices], target_features[target_indices]]
        )
        category_labels = torch.cat([category[source_indices], category[target_indices]])
        target_color = update.get("target_color")
        target_color = 1 - color if target_color is None else target_color.to(device)
        color_labels = torch.cat([color[source_indices], target_color[target_indices]])
        loss = outcome_loss(
            context["head"](features), category_labels, color_labels,
            color_count=len(recipe.get("color_vocabulary", text_data.COLORS)),
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite head warmup")
        loss.backward()
        optimizer.step()


def prepare(root, recipe, inputs, device):
    """Load the common text base, construct scene pools, head and optimizer."""
    parent = data.checked_path(inputs["parent"], root)
    model, text_tokenizer, provenance, view_type = text.load_model(root, parent, device)
    training_config = runtime.configuration(
        dict(
            lr=recipe["backbone_lr"],
            seed=recipe["seed"],
            lamb=recipe["lamb"],
            clip=recipe["clip"],
        )
    )
    model.lamb = recipe["lamb"]
    view = view_type(text_tokenizer, max_len=training_config["max_len"])
    records = data.training_records(
        root,
        dict(inputs, **{k: recipe[k] for k in ("protocol", "coverage", "r_support")}),
    )
    categories = {
        n: i for i, n in enumerate(sorted({r["category"] for r in records["base"]}))
    }
    color_vocabulary = tuple(recipe.get("color_vocabulary", text_data.COLORS))
    if color_vocabulary[:2] != text_data.COLORS:
        raise ValueError("The source color strata must retain red and blue as the first labels")
    if inputs.get("manifest"):
        declared = data.read_bound(inputs["manifest"], root).get("color_intervention")
        if declared and tuple(declared["vocabulary"]) != color_vocabulary:
            raise ValueError("The recipe and intervention manifest must use the same color vocabulary")
    pairs = {
        name: text_data.prepare_pairs(
            records[name], text_tokenizer, view, categories, training_config["max_len"],
            color_vocabulary=color_vocabulary,
        )
        for name in ("base", "update", "calibration", "internal")
    }
    if any(v["skipped"] for v in pairs.values()):
        raise ValueError("Tokenizer rejected a sealed intervention pair")
    if any(bool(((value["color"] < 0) | (value["color"] > 1)).any()) for value in pairs.values()):
        raise ValueError("The source sampling budget requires only red and blue descriptions")
    natural = text_data.natural_tokens(records["natural"], text_tokenizer, set())
    transforms = [
        view_type(text_tokenizer, (0.5, 1.0), 0.15, training_config["max_len"])
        for _ in range(2)
    ] + [
        view_type(text_tokenizer, (0.15, 0.5), 0.15, training_config["max_len"])
        for _ in range(6)
    ]
    rng = random.Random(recipe["seed"])
    pool_rng = random.Random(recipe["seed"] + 796314)
    category_rng = random.Random(recipe["seed"] + 796315)
    torch.manual_seed(recipe["seed"])
    head = torch.nn.Linear(model.backbone.embed_dim, len(categories) + len(color_vocabulary)).to(device)
    model_params = list(model.parameters())
    head_params = list(head.parameters())
    params = [*model_params, *head_params]
    groups = (
        params
        if recipe["protocol"] == "redblue33"
        else [
            dict(params=model_params, lr=recipe["backbone_lr"]),
            dict(params=head_params, lr=recipe["head_lr"]),
        ]
    )
    optimizer = torch.optim.AdamW(
        groups,
        lr=recipe["backbone_lr"],
        betas=(0.9, 0.999),
        weight_decay=training_config["weight_decay"],
    )
    return dict(
        model=model,
        head=head,
        optimizer=optimizer,
        params=params,
        pairs=pairs,
        natural=natural,
        transforms=transforms,
        rng=rng,
        pool_rng=pool_rng,
        category_rng=category_rng,
        config=training_config,
        provenance=provenance,
        categories=categories,
        device=device,
    )


def capture_rng(context):
    return dict(
        native=runtime.capture_rng(context["rng"]),
        pool=context["pool_rng"].getstate(),
        category=context["category_rng"].getstate(),
    )


def restore_rng(context, state):
    runtime.restore_rng(state["native"], context["rng"])
    context["pool_rng"].setstate(state["pool"])
    context["category_rng"].setstate(state["category"])


def train(
    root, recipe, inputs, output, *, device="cuda", stop_after=None, progress=None
):
    """Train with natural caption views and the selected intervention objective.

    The relation is fixed within an encoder update and periodically re-estimated
    on the calibration pool. Checkpoints retain all sampling streams for continuation.
    """
    recipe = dict(recipe)
    if recipe["protocol"] not in ("redblue33", "redblue109") or recipe["arm"] not in (
        "zero",
        "first",
    ):
        raise ValueError("Unsupported text intervention protocol or training condition")
    if recipe["pair_count"] != 32 or recipe["r_refresh"] != 64:
        raise ValueError("The protocol requires pair_count=32 and r_refresh=64")
    if recipe["protocol"] == "redblue109":
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    total = recipe["steps"]
    save_every = recipe.get("save_every", 128)
    if isinstance(total, bool) or not isinstance(total, int) or total < 1:
        raise ValueError("steps must be a positive integer")
    if (
        isinstance(save_every, bool)
        or not isinstance(save_every, int)
        or save_every < 1
    ):
        raise ValueError("save_every must be a positive integer")
    snapshots = set(recipe.get("snapshots", []))
    if any(
        isinstance(step, bool) or not isinstance(step, int) or not 0 <= step <= total
        for step in snapshots
    ):
        raise ValueError("Snapshot outside the training horizon")
    if stop_after is not None and (
        isinstance(stop_after, bool)
        or not isinstance(stop_after, int)
        or not 0 <= stop_after <= total
    ):
        raise ValueError("stop_after must lie within the unchanged training horizon")
    limit = total if stop_after is None else stop_after
    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    context = prepare(root, recipe, inputs, device)
    model = context["model"]
    head = context["head"]
    optimizer = context["optimizer"]
    run_identity = identity(dict(recipe=recipe, inputs=inputs))
    path = folder / "last.ckpt"
    start = 0
    relation = None
    fit_step = None
    losses = []
    saved = None
    if path.is_file():
        saved = text.load_checkpoint(path)
        if saved.get("identity") != run_identity:
            raise ValueError("Checkpoint belongs to another recipe/input")
        model.load_state_dict(text.text_state_dict(saved))
        head.load_state_dict(saved["fact_head"])
        optimizer.load_state_dict(saved["optimizer_states"][0])
        restore_rng(context, saved["rng_streams"])
        start = saved["global_step"]
        relation = saved["relations"]["RB"].to(device)
        fit_step = saved["train_R_fit_step"]
        losses = saved["losses"]
    else:
        warm(context, recipe)
    if len(losses) != start or not 0 <= start <= limit:
        raise ValueError(
            "Cannot resume beyond the requested stop or with an inconsistent loss history"
        )
    snapshot = folder / "snapshots" / f"step-{start:06d}.ckpt"
    if saved is not None and start in snapshots and not snapshot.is_file():
        write_tensor(snapshot, saved)
    model.train()
    started = time.time()

    def save(step):
        payload = dict(
            format="worldrep-text-posttraining-v1",
            identity=run_identity,
            recipe=recipe,
            inputs=inputs,
            global_step=step,
            state_dict={"model." + k: v for k, v in model.state_dict().items()},
            fact_head=head.state_dict(),
            relations={"RB": relation.detach().cpu()},
            optimizer_states=[optimizer.state_dict()],
            rng_streams=capture_rng(context),
            rng=runtime.capture_rng(context["rng"]),
            hyper_parameters=dict(
                arch="small" if model.backbone.embed_dim == 384 else "base",
                modality="text",
                objective="lejepa",
            ),
            train_R_fit_step=fit_step,
            losses=losses,
        )
        if step in snapshots or step == limit:
            write_tensor(folder / "snapshots" / f"step-{step:06d}.ckpt", payload)
        write_tensor(path, payload)

    if relation is None:
        relation, _ = (
            fit_relation(model, context["pairs"]["calibration"], device)
            if recipe["arm"] == "first"
            else (torch.eye(model.backbone.embed_dim, device=device), 0.0)
        )
        fit_step = 0
        if 0 in snapshots or limit == 0:
            save(0)
    for step in range(start, limit):
        if (
            recipe["arm"] == "first"
            and step % recipe["r_refresh"] == 0
            and fit_step != step
        ):
            relation, _ = fit_relation(model, context["pairs"]["calibration"], device)
            fit_step = step
        pair_indices, chunks = draw(context, recipe)
        optimizer.zero_grad(set_to_none=True)
        zero = 0.0
        for weight, chunk in zip((0.5, 0.25, 0.25), chunks, strict=True):
            views = text_data.training_views(chunk, context["transforms"])
            with runtime.autocast(context["config"], device):
                loss = weight * lejepa.zero_order_loss(model, views, device).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite natural loss")
            loss.backward()
            zero += float(loss.detach())
        fit = nd = None
        if recipe["arm"] == "first":
            update = context["pairs"]["update"]
            with paired_forward_mode(model.backbone, device):
                x = model.backbone(update["source"][pair_indices].to(device))
                y = model.backbone(update["target"][pair_indices].to(device))
                cat, col = (update[k][pair_indices].to(device) for k in ("category", "color"))
                target_color = update.get("target_color")
                target_color = target_color[pair_indices].to(device) if target_color is not None else None
                fit, nd = first_order_loss(
                    head, relation, x, y, cat, col,
                    color_count=len(recipe.get("color_vocabulary", text_data.COLORS)),
                    target_color=target_color,
                )
                extra = recipe["fit_weight"] * fit + recipe["nd_weight"] * nd
                if not torch.isfinite(extra):
                    raise FloatingPointError("Nonfinite intervention loss")
                extra.backward()
        norm = torch.nn.utils.clip_grad_norm_(
            context["params"], recipe["clip"], error_if_nonfinite=True
        )
        optimizer.step()
        step_record = dict(
            step=step + 1,
            zero=zero,
            fit=float(fit.detach()) if fit is not None else None,
            nd=float(nd.detach()) if nd is not None else None,
            gradient_norm=float(norm),
        )
        losses.append(step_record)
        if progress:
            progress(step_record)
        if (step + 1) % save_every == 0 or step + 1 in snapshots or step + 1 == limit:
            save(step + 1)
    if limit == total and recipe["arm"] == "first" and fit_step != limit:
        relation, _ = fit_relation(model, context["pairs"]["calibration"], device)
        fit_step = limit
        save(limit)
    result = dict(
        state="completed" if limit == recipe["steps"] else "paused",
        checkpoint=binding(path),
        global_step=limit,
        recipe=recipe,
        identity=run_identity,
        seconds=time.time() - started,
        losses=losses,
    )
    write_json(folder / "summary.json", result)
    return result
