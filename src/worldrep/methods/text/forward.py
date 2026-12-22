"""Deterministic paired encoding for text intervention learning."""

from contextlib import contextmanager
import torch


@contextmanager
def paired_forward_mode(backbone, device):
    """Disable dropout and autocast while preserving the caller's gradient mode."""
    modes = [(module, module.training) for module in backbone.modules()]
    try:
        backbone.eval()
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            yield
    finally:
        for module, mode in modes:
            module.training = mode
