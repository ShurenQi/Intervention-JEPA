"""Training configuration, precision and random-state persistence."""

from contextlib import nullcontext
import math
import random

DEFAULTS = dict(
    lr=1e-5, weight_decay=0.05, lamb=0.02, clip=1.0, max_len=64, bf16=True, seed=42
)


def configuration(cfg=None):
    result = dict(DEFAULTS)
    result.update(cfg or {})
    if isinstance(result["max_len"], bool) or not isinstance(result["max_len"], int):
        raise ValueError("max_len must be an integer")
    for key in ("lr", "weight_decay", "lamb", "clip"):
        if not math.isfinite(result[key]) or result[key] < 0:
            raise ValueError("Invalid training value: " + key)
    if result["lr"] <= 0 or result["max_len"] < 3:
        raise ValueError("Require a positive learning rate and at least three tokens")
    return result


def autocast(cfg, device):
    import torch

    return (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if cfg["bf16"] and str(device).startswith("cuda")
        else nullcontext()
    )


def capture_rng(rng):
    import torch
    import numpy as np

    return dict(
        python=random.getstate(),
        numpy=np.random.get_state(),
        torch=torch.get_rng_state(),
        data=rng.getstate(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    )


def restore_rng(state, rng):
    import torch
    import numpy as np

    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    rng.setstate(state["data"])
    if state.get("cuda") is not None:
        if not torch.cuda.is_available():
            raise ValueError("Cannot resume CUDA RNG state without CUDA")
        torch.cuda.set_rng_state_all(state["cuda"])
