from contextlib import contextmanager
import torch


@contextmanager
def paired_forward_mode(backbone, device):
    modes = [(module, module.training) for module in backbone.modules()]
    try:
        backbone.eval()
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            yield
    finally:
        for module, mode in modes:
            module.training = mode
