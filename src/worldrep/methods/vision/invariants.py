"""Conditions for deterministic spatial encoders."""

from torch import nn


def require_deterministic_carrier(encoder):
    for module in encoder.modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            raise ValueError(
                "Statistical gradient cache requires a batch-independent encoder"
            )
        if isinstance(module, nn.Dropout) and module.p:
            raise ValueError(
                "Statistical gradient cache requires a deterministic encoder"
            )
        if getattr(module, "drop_prob", 0):
            raise ValueError(
                "Statistical gradient cache requires zero stochastic depth"
            )
