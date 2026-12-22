from torch import Tensor, nn


class OutcomeHead(nn.Module):

    def __init__(self, channels: int):
        super().__init__()
        self.readout = nn.Linear(channels, 4)

    def forward(self, U: Tensor):
        return self.readout(U)
