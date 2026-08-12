import torch
from torch import nn

from .general import BoundModule


class BoundParallel(BoundModule):
    """
    Concatenates the outputs of its subnetworks. Without a split size every subnetwork sees the
    whole input, and summing the squared per-subnetwork inequalities gives sqrt(sum_i L_i^2).
    With a split size the input is partitioned across subnetworks, the displacements
    ||x_i - c_i|| then sum to ||x - c||, and max_i L_i suffices.
    """

    def __init__(self, module, factory, **kwargs):
        super().__init__(module, factory, **kwargs)

        self.split_size = module.split_size
        self.subnetworks = nn.ModuleList([factory.build(network) for network in module.subnetworks])

    def _merge(self, constants):
        # Reduced pairwise rather than over a stack, so that a constant living on another device
        # than its neighbours - a parameterless subnetwork next to one holding CUDA weights -
        # still combines by scalar promotion.
        if self.split_size is None:
            return sum(constant.square() for constant in constants).sqrt()

        merged = constants[0]
        for constant in constants[1:]:
            merged = torch.maximum(merged, constant)

        return merged

    def global_lipschitz(self):
        return self._merge([bound_module.global_lipschitz() for bound_module in self.subnetworks])

    def _local_lipschitz(self, c):
        if self.split_size is None:
            return self._merge([bound_module.local_lipschitz(c) for bound_module in self.subnetworks])

        return self._merge([
            bound_module.local_lipschitz(c_split)
            for bound_module, c_split in zip(self.subnetworks, c.split(self.split_size, dim=-1))
        ])
