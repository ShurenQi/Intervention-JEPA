"""Caption decoder training and fixed-map evaluation."""

from pathlib import Path
from worldrep.common.runtime import binding
from worldrep.common.io import identity, write_json, write_tensor
from worldrep.data.features import load_rows, vision_rows
import math
import time


def caption_loss_sum(torch, decoder, condition, tokens):
    """Sum token cross-entropy over non-padding targets."""
    from torch.nn import functional as F

    bert = decoder.decoder.bert
    words = bert.embeddings.word_embeddings
    inputs = tokens[:, :-1]
    targets = tokens[:, 1:]
    valid = targets.ne(decoder.decoder.pad_id)
    mask = torch.cat(
        [torch.ones_like(inputs[:, :1]), inputs.ne(decoder.decoder.pad_id)], dim=1
    )
    hidden = bert(
        inputs_embeds=torch.cat(
            [decoder.prefix(condition)[:, None], words(inputs)], dim=1
        ),
        attention_mask=mask,
    ).last_hidden_state[:, 1:]
    logits = F.linear(hidden[valid], words.weight)
    return F.cross_entropy(logits.float(), targets[valid], reduction="sum")


def validate_stop_after(stop_after):
    if stop_after is not None and (
        isinstance(stop_after, bool)
        or not isinstance(stop_after, int)
        or stop_after < 0
    ):
        raise ValueError("Decoder stop_after must be a nonnegative update count")


def train(
    root, recipe, tokens, latents, mapping, output, *, stop_after=None, progress=None
):
    """Train a caption decoder on fixed, normalized text representations."""
    validate_stop_after(stop_after)
    import torch
    from prh.models import CaptionDecoder
    from stable_pretraining.optim.lr_scheduler import LinearWarmupCosineAnnealing

    folder = Path(output)
    folder.mkdir(parents=True, exist_ok=True)
    device = recipe.get("device", "cpu")
    if len(tokens) != len(latents) or latents.shape[1] != recipe["width"]:
        raise ValueError("Caption token/feature rows disagree")
    per_epoch = len(tokens) // recipe["batch_size"]
    total = recipe["scheduler_steps"]
    limit = min(recipe["steps"], recipe["steps"] if stop_after is None else stop_after)
    torch.manual_seed(recipe["seed"])
    decoder = CaptionDecoder(recipe["pad_id"], recipe["width"], arch="small").to(device)
    decoder.mu.copy_(mapping.mean_y[0].to(device))
    optimizer = torch.optim.AdamW(
        decoder.parameters(),
        lr=recipe["lr"],
        weight_decay=0.05,
        betas=(0.9, 0.999),
        fused=False,
    )
    scheduler = LinearWarmupCosineAnnealing(
        optimizer,
        total_steps=total,
        start_factor=0.01,
        end_lr=recipe["lr"] / 1000,
        peak_step=0.05,
    )
    recipe_identity = identity(recipe)
    path = folder / "last.pt"
    losses = []
    elapsed = 0.0
    if path.is_file():
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["identity"] != recipe_identity:
            raise ValueError("Decoder resume recipe changed")
        if saved["step"] != len(saved["losses"]) or not 0 <= saved["step"] <= limit:
            raise ValueError(
                "Cannot resume beyond the requested stop or with an inconsistent loss history"
            )
        decoder.load_state_dict(saved["decoder"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"].cpu())
        if str(device).startswith("cuda") and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        losses = saved["losses"]
        elapsed = saved.get("training_seconds", 0.0)
        snapshot = folder / "snapshots" / f"step-{saved['step']:06d}.pt"
        if saved["step"] in recipe.get("snapshots", []) and not snapshot.is_file():
            write_tensor(snapshot, saved)
    started = time.perf_counter()
    shuffled_epoch = -1

    def save(step):
        saved = dict(
            identity=recipe_identity,
            recipe=recipe,
            step=step,
            decoder=decoder.state_dict(),
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            rng=torch.get_rng_state(),
            cuda_rng=(
                torch.cuda.get_rng_state_all()
                if str(device).startswith("cuda")
                else None
            ),
            losses=losses,
            training_seconds=elapsed + time.perf_counter() - started,
        )
        if step in recipe.get("snapshots", []) or step == limit:
            write_tensor(folder / "snapshots" / f"step-{step:06d}.pt", saved)
        write_tensor(path, saved)

    if not losses and (limit == 0 or 0 in recipe.get("snapshots", [])):
        save(0)
    for step in range(len(losses), limit):
        epoch, offset = divmod(step, per_epoch)
        if epoch != shuffled_epoch:
            order = torch.randperm(
                len(tokens),
                generator=torch.Generator().manual_seed(recipe["seed"] + epoch),
            )
            shuffled_epoch = epoch
        indices = order[
            offset * recipe["batch_size"] : (offset + 1) * recipe["batch_size"]
        ]
        batch = tokens[indices].long()
        targets = int(batch[:, 1:].ne(recipe["pad_id"]).sum())
        with torch.no_grad():
            condition = decoder.condition(latents[indices].to(device), recipe["noise"])
        optimizer.zero_grad(set_to_none=True)
        loss_total = 0.0
        for texts, prefix in zip(
            batch.split(recipe["microbatch"]),
            condition.split(recipe["microbatch"]),
            strict=True,
        ):
            length = int(texts.ne(recipe["pad_id"]).sum(1).max())
            with torch.autocast(
                device_type=torch.device(device).type,
                dtype=torch.bfloat16,
                enabled=recipe["precision"] == "bf16",
            ):
                loss = (
                    caption_loss_sum(
                        torch, decoder, prefix, texts[:, :length].to(device)
                    )
                    / targets
                )
            loss.backward()
            loss_total += float(loss.detach())
        if not math.isfinite(loss_total):
            raise FloatingPointError("Nonfinite decoder training loss")
        torch.nn.utils.clip_grad_norm_(
            decoder.parameters(), 1.0, error_if_nonfinite=True
        )
        optimizer.step()
        if step < total:
            scheduler.step()
        else:
            for group in optimizer.param_groups:
                group["lr"] = recipe.get("post_schedule_lr", recipe["lr"] / 1000)
        losses.append(loss_total)
        row = dict(
            step=step + 1,
            total=recipe["steps"],
            loss=loss_total,
            lr=optimizer.param_groups[0]["lr"],
        )
        if progress:
            progress(row)
        if (
            (step + 1) % recipe.get("save_every", 128) == 0
            or step + 1 in recipe.get("snapshots", [])
            or step + 1 == limit
        ):
            save(step + 1)
    result = dict(
        state="completed" if limit == recipe["steps"] else "paused",
        step=len(losses),
        recipe=recipe,
        checkpoint=binding(path),
        losses=losses,
    )
    write_json(folder / "summary.json", result)
    return result


def generate(decoder, mapping, images, *, batch_size=32, max_length=32, device="cpu"):
    import torch

    with torch.inference_mode():
        mapped = torch.nn.functional.normalize(mapping.transform(images), dim=-1)
        if not torch.isfinite(mapped).all():
            raise FloatingPointError("Nonfinite image conditions")
        output = []
        for chunk in mapped.split(batch_size):
            output.extend(
                decoder.generate(chunk.to(device), max_len=max_length, beam=1)
            )
        return output


def measurements(predictions, references):
    """Compute corpus scores and per-image metrics for generated captions."""
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider

    normalize = lambda text: " ".join(
        "".join(
            character
            for character in text.lower()
            if character.isalnum() or character == " "
        ).split()
    )
    actual = {i: [normalize(text)] for i, text in enumerate(predictions)}
    expected = {
        i: [normalize(text) for text in group] for i, group in enumerate(references)
    }
    bleu, bleu_rows = Bleu(4).compute_score(expected, actual, verbose=0)
    cider, cider_rows = Cider().compute_score(expected, actual)
    return dict(CIDEr=float(cider), **{"BLEU-4": float(bleu[3])}), [
        dict(CIDEr=float(cider_rows[i]), **{"BLEU-4": float(bleu_rows[3][i])})
        for i in range(len(predictions))
    ]


def evaluate(
    root,
    recipe,
    checkpoint,
    maps,
    images,
    references,
    photo_ids,
    output,
    *,
    image_paths=None,
):
    """Average caption metrics over all fixed maps."""
    import torch
    from prh.models import CaptionDecoder
    from prh.pairfree import Map
    from worldrep.data import records as data

    if len(images) != len(references) or len(images) != len(photo_ids):
        raise ValueError("Caption validation roster mismatch")
    saved = torch.load(
        data.checked_path(checkpoint, root),
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    device = recipe.get("device", "cpu")
    decoder = CaptionDecoder(recipe["pad_id"], recipe["width"], arch="small")
    decoder.load_state_dict(saved["decoder"])
    decoder.to(device).eval()
    rows = []
    for row in maps:
        mapping = Map.load(data.checked_path(row["map"], root))
        generated = generate(
            decoder,
            mapping,
            images,
            batch_size=recipe.get("decode_batch", 32),
            max_length=recipe.get("max_length", 32),
            device=device,
        )
        metrics, per_photo = measurements(generated, references)
        image_ce = None
        if recipe.get("image_cross_entropy", False):
            from prh.models import tokenizer

            tok = tokenizer()
            tokens = tok(
                [text for group in references for text in group],
                padding="max_length",
                truncation=True,
                max_length=64,
                return_tensors="pt",
            ).input_ids
            condition = torch.nn.functional.normalize(
                mapping.transform(images), dim=-1
            ).repeat_interleave(torch.tensor([len(group) for group in references]), 0)
            nll = 0.0
            count = 0
            with torch.inference_mode():
                for start in range(0, len(tokens), 8):
                    batch = tokens[start : start + 8]
                    length = int(batch.ne(tok.pad_token_id).sum(1).max())
                    nll += float(
                        caption_loss_sum(
                            torch,
                            decoder,
                            condition[start : start + len(batch)].to(device),
                            batch[:, :length].to(device),
                        )
                    )
                    count += int(batch[:, 1:length].ne(tok.pad_token_id).sum())
            image_ce = nll / count
        result = dict(
            solver_seed=row["solver_seed"],
            map=row["map"],
            photo_ids=photo_ids,
            captions=generated,
            references=references,
            per_photo=[
                dict(photo_id=key, **values)
                for key, values in zip(photo_ids, per_photo, strict=True)
            ],
            metrics=metrics,
            image_ce=image_ce,
            checkpoint=checkpoint,
        )
        if image_paths is not None:
            result["image_paths"] = image_paths
        write_json(
            Path(output) / ("wp-" + str(row["solver_seed"]) + ".json"), result
        )
        rows.append(result)
    from statistics import mean, stdev

    metrics = {
        key: dict(
            mean=mean(r["metrics"][key] for r in rows),
            sample_sd=stdev(r["metrics"][key] for r in rows) if len(rows) > 1 else None,
        )
        for key in ("CIDEr", "BLEU-4")
    }
    result = dict(
        state="completed",
        checkpoint=checkpoint,
        repeats=len(rows),
        metrics=metrics,
        runs=rows,
    )
    write_json(Path(output) / "summary.json", result)
    return result


def train_from_inputs(root, recipe, inputs, output, device, stop_after, pf):
    """Load configured inputs for caption training."""
    import json
    from worldrep.data.records import checked_path

    validate_stop_after(stop_after)
    recipe["device"] = device or recipe.get("device", "cpu")
    recipe["inputs_identity"] = identity(inputs)
    mapping = pf.Map.load(checked_path(inputs["map"], root))
    return train(
        root,
        recipe,
        load_rows(inputs["tokens"], root),
        load_rows(inputs["latents"], root),
        mapping,
        output,
        stop_after=stop_after,
        progress=lambda row: print(json.dumps(row), flush=True),
    )


def evaluate_from_inputs(root, recipe, inputs, output, device):
    """Load configured inputs for caption evaluation."""
    from worldrep.data.records import read_bound
    from worldrep.data.records import flickr_captions

    images = (
        vision_rows(inputs["vision"], inputs["photo_ids"], root)
        if inputs.get("photo_ids")
        else load_rows(inputs["vision"], root, key=inputs.get("vision_key", "rows"))
    )
    if images.ndim == 3:
        from unpaired_rosetta.embeddings import reduce_texts

        images = reduce_texts(images)
    refs = (
        flickr_captions(
            inputs["annotations"],
            root,
            split=recipe["split"],
            photo_ids=inputs["photo_ids"],
        )
        if inputs.get("annotations")
        else read_bound(inputs["references"], root)
    )
    recipe["device"] = device or recipe.get("device", "cpu")
    return evaluate(
        root,
        recipe,
        inputs["checkpoint"],
        inputs["maps"],
        images,
        refs["references"],
        refs["photo_ids"],
        output,
        image_paths=refs.get("image_paths"),
    )
