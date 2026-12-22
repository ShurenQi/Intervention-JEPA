"""Text encoders with model-specific pooling rules."""

from pathlib import Path
from worldrep.common.runtime import offline_mode
from worldrep.models.identity import PUBLIC_MODELS, MODEL_REVISIONS
from worldrep.models.identity import loading_options

NEW_TOKENS = 128
QWEN_WIT_REVISION = MODEL_REVISIONS[PUBLIC_MODELS["qwen"]]


def qwen_wit_layers(features, checkpoint, texts, *, batch_size=32, device=None):
    """Extract PRH layer means from the pinned Qwen checkpoint."""
    import hashlib
    import json

    if batch_size not in (8, 16, 32, 64):
        raise ValueError("Qwen WIT inference_batch must be 8, 16, 32 or 64")
    if str(checkpoint) == PUBLIC_MODELS["qwen"]:
        from huggingface_hub import snapshot_download

        checkpoint = snapshot_download(
            repo_id=PUBLIC_MODELS["qwen"],
            revision=QWEN_WIT_REVISION,
            local_files_only=offline_mode(),
        )
    snapshot = Path(checkpoint).resolve(strict=True)
    model = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    if tuple(
        model.get(key) for key in ("model_type", "hidden_size", "num_hidden_layers")
    ) != ("qwen3", 4096, 36):
        raise ValueError("WIT requires the 36-layer Qwen3-8B language model")

    selected_device = device or features.DEVICE
    identity = hashlib.sha256(f"{snapshot}|{selected_device}".encode()).hexdigest()[:16]
    key = f"qwen3-{identity}-8b"
    previous = features.TEXT_MODELS.get(key)
    previous_device = features.DEVICE
    features.TEXT_MODELS[key] = str(snapshot)
    features.DEVICE = selected_device
    try:
        return features.embed_texts(key, texts, layers=True, batch_size=batch_size)
    finally:
        features.DEVICE = previous_device
        if previous is None:
            features.TEXT_MODELS.pop(key, None)
        else:
            features.TEXT_MODELS[key] = previous


def checkpoint_location(kind, value, root=None):
    """Resolve a trained checkpoint or a public model snapshot."""
    if isinstance(value, str) and value == PUBLIC_MODELS.get(kind):
        return value
    from worldrep.data.records import checked_path

    return checked_path(value, root)


def autoregressive_mean(
    torch, model, input_ids, attention_mask, eos, pad, steps=NEW_TOKENS
):
    """Mean causal states from the final prompt token through the EOS-predictor state."""
    lengths = attention_mask.sum(dim=1)
    positions = (attention_mask.cumsum(dim=1) - 1).masked_fill(attention_mask == 0, 1)
    with torch.inference_mode():
        model_inputs = dict(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=positions,
            use_cache=True,
        )
        output = model.model(**model_inputs)
        hidden = output.last_hidden_state[:, -1]
        pooled = torch.zeros_like(hidden, dtype=torch.float32)
        counts = torch.zeros_like(lengths)
        active = torch.ones_like(lengths, dtype=torch.bool)
        for step in range(steps):
            pooled.add_(hidden.float().masked_fill(~active[:, None], 0))
            counts.add_(active)
            if step + 1 == steps:
                break
            tokens = model.lm_head(hidden).argmax(dim=-1)
            active = active & ~(tokens[:, None] == eos).any(dim=1)
            if not active.any():
                break
            attention_mask = torch.cat(
                (attention_mask, active[:, None].to(attention_mask.dtype)), dim=1
            )
            output = model.model(
                input_ids=tokens.masked_fill(~active, pad)[:, None],
                attention_mask=attention_mask,
                position_ids=(lengths + step)[:, None],
                past_key_values=output.past_key_values,
                use_cache=True,
            )
            hidden = output.last_hidden_state[:, -1]
        return (pooled / counts[:, None]).cpu(), counts.cpu()


class QwenGenerativeEncoder:
    """Pool Qwen states along the benchmark's generated description trajectory."""

    def __init__(self, torch, checkpoint, device="cuda:0"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from modalities.image_captions.generative import BATCH_SIZE

        self.torch = torch
        self.device = device
        self.request_batch = BATCH_SIZE
        self.tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, **loading_options(checkpoint)
        )
        self.tokenizer.padding_side = "left"
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                checkpoint,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                **loading_options(checkpoint),
            )
            .to(self.device)
            .eval()
        )
        if (
            self.model.config.model_type != "qwen3"
            or self.model.config.hidden_size != 4096
        ):
            raise ValueError("Require the pinned Qwen3-8B backbone")
        eos = self.model.generation_config.eos_token_id
        if not eos:
            raise ValueError(
                "The pinned Qwen model does not provide generation EOS token IDs"
            )
        self.eos = torch.tensor(
            [eos] if isinstance(eos, int) else eos, device=self.device
        )
        self.pad = self.tokenizer.pad_token_id
        if self.pad is None:
            self.pad = int(self.eos[0])
        self.requests = 0
        self.pooled_tokens = 0

    def encode(self, prompts):
        chats = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            for prompt in prompts
        ]
        raw_ids = self.tokenizer(chats)["input_ids"]
        padded = self.tokenizer.pad(
            {"input_ids": raw_ids}, padding=True, return_tensors="pt"
        )
        ids, mask = padded["input_ids"], padded["attention_mask"]
        if [row[valid.bool()].tolist() for row, valid in zip(ids, mask)] != raw_ids:
            raise ValueError("Input padding changed the Rosetta token IDs")
        pooled, counts = autoregressive_mean(
            self.torch,
            self.model,
            ids.to(self.device),
            mask.to(self.device),
            self.eos,
            self.pad,
        )
        self.requests += len(prompts)
        self.pooled_tokens += int(counts.sum())
        return pooled

    def groups(self, groups, dtype):
        from modalities.image_captions.embed import embed_texts

        return embed_texts(self.encode, groups, dtype, self.request_batch)


def build_encoder(kind, checkpoint, device="cpu", batch_size=128):
    """Construct the selected text encoder and pooling rule."""
    import torch
    from transformers import AutoTokenizer, AutoModel

    checkpoint = str(checkpoint)
    if kind in ("jepa", "ntp"):
        from prh.models import TextEncoder
        from worldrep.models.identity import tokenizer

        text_tokenizer = (
            tokenizer(checkpoint) if Path(checkpoint).is_dir() else tokenizer()
        )
        model = (
            TextEncoder.from_checkpoint(checkpoint, text_tokenizer.pad_token_id)
            .to(device)
            .eval()
        )
        if bool(model.causal) != (kind == "ntp"):
            raise ValueError(
                "Encoder kind must match the checkpoint: ntp uses causal mean pooling; jepa uses bidirectional CLS"
            )

        def encode(texts):
            with torch.inference_mode():
                x = text_tokenizer(
                    list(texts),
                    padding=True,
                    truncation=True,
                    max_length=64,
                    return_tensors="pt",
                ).input_ids.to(device)
                return model(x).float().cpu()

        return encode
    if kind == "mpnet":
        text_tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, **loading_options(checkpoint)
        )
        model = (
            AutoModel.from_pretrained(
                checkpoint, dtype=torch.bfloat16, **loading_options(checkpoint)
            )
            .to(device)
            .eval()
        )

        def encode(texts):
            with torch.inference_mode():
                inputs = text_tokenizer(
                    [x.strip() for x in texts],
                    padding=True,
                    truncation="longest_first",
                    max_length=384,
                    return_tensors="pt",
                ).to(device)
                hidden = model(**inputs).last_hidden_state
                mask = inputs["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                return (
                    torch.nn.functional.normalize(
                        (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9), dim=1
                    )
                    .float()
                    .cpu()
                )

        def grouped_features(groups):
            from modalities.image_captions.embed import DEFAULT_BATCH_SIZE, embed_texts
            from unpaired_rosetta.embeddings import reduce_texts

            return reduce_texts(
                embed_texts(encode, groups, torch.bfloat16, DEFAULT_BATCH_SIZE)
            )

        encode.grouped = grouped_features
        return encode
    if kind == "clip":
        from transformers import CLIPModel

        text_tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, **loading_options(checkpoint)
        )
        model = (
            CLIPModel.from_pretrained(checkpoint, **loading_options(checkpoint))
            .to(device)
            .eval()
        )

        def encode(texts):
            with torch.inference_mode():
                inputs = text_tokenizer(
                    list(texts),
                    padding=True,
                    truncation=True,
                    max_length=77,
                    return_tensors="pt",
                ).to(device)
                value = model.get_text_features(**inputs)
                if not torch.is_tensor(value):
                    value = value.pooler_output
                return value.float().cpu()

        return encode
    if kind == "qwen":
        from modalities.image_captions.generative import GENERATION_PROMPT

        model = QwenGenerativeEncoder(torch, checkpoint, device=device)

        def encode(texts):
            groups = [[GENERATION_PROMPT.format(x)] * 3 for x in texts]
            from unpaired_rosetta.embeddings import reduce_texts

            return torch.nn.functional.normalize(
                reduce_texts(model.groups(groups, torch.float32)).float(), dim=-1
            )

        def grouped_features(groups):
            from unpaired_rosetta.embeddings import reduce_texts

            prompts = [
                [GENERATION_PROMPT.format(text) for text in group for _ in range(3)]
                for group in groups
            ]
            return reduce_texts(model.groups(prompts, torch.float32))

        encode.grouped = grouped_features
        return encode
    if kind == "qwen_embedding":
        from importlib.metadata import version

        expected = {"transformers": "5.12.0", "sentence-transformers": "5.7.0"}
        if any(version(name) != required for name, required in expected.items()):
            raise ValueError(
                "Qwen3-8B (Emb.) requires the pinned author embedding environment: "
                + str(expected)
            )
        from modalities.image_captions.encoders import SentenceEncoder

        model = SentenceEncoder(
            checkpoint,
            torch.bfloat16,
            torch.device(device),
            **loading_options(checkpoint),
        ).eval()
        from modalities.image_captions.embed import embed_texts

        def encode(texts):
            return (
                embed_texts(model, [[x] for x in texts], torch.bfloat16, 16)[:, 0]
                .float()
                .cpu()
            )

        def raw_grouped_features(groups):
            return embed_texts(model, groups, torch.bfloat16, 16)

        def grouped_features(groups):
            from unpaired_rosetta.embeddings import reduce_texts

            return reduce_texts(raw_grouped_features(groups)).float()

        encode.raw_grouped = raw_grouped_features
        encode.grouped = grouped_features
        return encode
    raise ValueError("Unknown encoder/pooling protocol: " + kind)


def encode_rows(encoder, texts, batch_size=128, normalize=False):
    import torch

    chunks = [
        encoder(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)
    ]
    values = torch.cat(chunks)
    if not torch.isfinite(values).all():
        raise FloatingPointError("Nonfinite text features")
    return torch.nn.functional.normalize(values, dim=-1) if normalize else values


def grouped_rows(encoder, captions, batch_size=128):
    """Reduce each image's captions using the encoder-specific pooling rule.

    For encoders without a grouped rule, normalize each caption in FP32, sum
    within each image, renormalize and store BF16 states."""
    import torch

    if hasattr(encoder, "grouped"):
        return encoder.grouped(captions).cpu()
    lengths = [len(x) for x in captions]
    values = encode_rows(
        encoder, [t for group in captions for t in group], batch_size, normalize=True
    ).float()
    ids = torch.arange(len(captions)).repeat_interleave(torch.tensor(lengths))
    sums = torch.zeros(len(captions), values.shape[1]).index_add_(0, ids, values)
    return torch.nn.functional.normalize(sums, dim=-1).bfloat16()


def verify_feature_agreement(observed, reference, minimum_mean_cosine=0.999):
    import torch

    if observed.shape != reference.shape:
        raise ValueError("Feature parity shape mismatch")
    cosine = torch.nn.functional.cosine_similarity(
        observed.float(), reference.float(), dim=-1
    )
    if not torch.isfinite(cosine).all() or float(cosine.mean()) < minimum_mean_cosine:
        raise ValueError("Feature parity failed")
    return dict(mean_cosine=float(cosine.mean()), minimum_cosine=float(cosine.min()))
