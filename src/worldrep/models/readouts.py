"""Affine readout for RGB and object-box occupancy."""

from torch import Tensor, nn


class OutcomeHead(nn.Module):
    """Shared affine outcome readout for source and transported patch features.

    The four output channels are patch-mean linear RGB and object-box occupancy.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.readout = nn.Linear(channels, 4)

    def forward(self, U: Tensor):
        return self.readout(U)
