import torch
from torch import nn

from .general import BoundModule


class BoundSequential(BoundModule):
    def __init__(self, sequential, factory, **kwargs):
        super().__init__(sequential, factory, **kwargs)
        self.bound_sequential = nn.Sequential(*list(map(factory.build, sequential)))

    def lipschitz(self):
        # The accumulator starts as a plain float so that the first factor sets the device and
        # dtype, rather than a CPU tensor forcing them.
        L_total = 1.0
        for bound_module in self.bound_sequential:
            L_total = L_total * bound_module.lipschitz()

        return torch.as_tensor(L_total)

    def _pointwise_lipschitz(self, c):
        L_total = 1.0
        for bound_module in self.bound_sequential:
            L_total = L_total * bound_module.pointwise_lipschitz(c)
            c = bound_module(c)

        return torch.as_tensor(L_total)
