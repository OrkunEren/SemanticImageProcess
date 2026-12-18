import torch
from torch import nn


class LinearModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.linear = nn.Linear(1, 1)

    def forward(self, x: torch.Tensor):
        return self.linear(x)