"""BERT JEPA checkpoints and bidirectional CLS encoding."""

from __future__ import annotations
import importlib
from pathlib import Path
from worldrep.common.runtime import numeric_environment
from worldrep.models.upstream import context as upstream_context

numeric_environment()
import torch

TEXT_ARCHITECTURES = {384: "small", 768: "base"}


def load_checkpoint(path):
    return torch.load(Path(path), map_location="cpu", weights_only=False, mmap=True)


def _text_architecture(state):
    matrix = state.get("backbone.bert.embeddings.word_embeddings.weight")
    if (
        not torch.is_tensor(matrix)
        or matrix.ndim != 2
        or matrix.shape[0] != 30522
        or matrix.shape[1] not in TEXT_ARCHITECTURES
    ):
        raise ValueError("Expected a bidirectional BERT-S or BERT-B checkpoint")
    return TEXT_ARCHITECTURES[matrix.shape[1]]


def text_state_dict(checkpoint):
    """Read the complete LeJEPA state, including projector and SIGReg buffers."""
    full = checkpoint.get("state_dict", {})
    state = {k[6:]: v for k, v in full.items() if k.startswith("model.")}
    if not state or not any(k.startswith("projector.") for k in state):
        raise ValueError(
            "Expected a complete LeJEPA checkpoint with projector and regularizer"
        )
    if not any(k.startswith("sigreg.") for k in state):
        raise ValueError("Missing SIGReg state")
    arch = _text_architecture(state)
    hparams = checkpoint.get("hyper_parameters", {})
    expected = dict(arch=arch, modality="text", objective="lejepa")
    if any(hparams.get(key, value) != value for key, value in expected.items()):
        raise ValueError(
            "Checkpoint metadata differs from the LeJEPA text architecture"
        )
    for value in state.values():
        if (
            torch.is_tensor(value)
            and value.is_floating_point()
            and not torch.isfinite(value).all()
        ):
            raise FloatingPointError("Nonfinite LeJEPA state")
    return state


def load_model(root, checkpoint, device):
    """Load the complete text JEPA and its tokenizer from a checkpoint.

    The model retains its projector and SIGReg state for training; representation
    measurements use the bidirectional backbone CLS states."""
    payload = load_checkpoint(checkpoint)
    state = text_state_dict(payload)
    arch = _text_architecture(state)
    with upstream_context(root) as (_, provenance):
        models = importlib.import_module("prh.models")
        views = importlib.import_module("prh.views")
        LeJEPA = importlib.import_module("stable_pretraining.methods.lejepa").LeJEPA

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            text_tokenizer = models.tokenizer()
            model = LeJEPA(f"vit_{arch}_patch16_224", lamb=0.02)
            model.backbone = models.TextEncoder(text_tokenizer.pad_token_id, arch=arch)
        model.load_state_dict(state, strict=True)
        view_class = views.TextView
    return (
        model.to(device),
        text_tokenizer,
        dict(
            source=provenance,
            pooling="raw final bidirectional CLS",
            native_projector=True,
            native_sigreg=True,
            strict_native_state=True,
        ),
        view_class,
    )


def encode_tokens(model, ids, device, batch_size):
    """Read raw CLS states in evaluation mode and restore the model training flag."""
    if len(ids) == 0:
        return torch.empty((0, model.backbone.embed_dim), dtype=torch.float32)
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            return torch.cat(
                [
                    model.backbone(ids[i : i + batch_size].to(device)).float().cpu()
                    for i in range(0, len(ids), batch_size)
                ]
            )
    finally:
        model.train(was_training)
