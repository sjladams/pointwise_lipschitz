import torch
from torch import nn

from .general import BoundModule


class BoundMerge(BoundModule):
    """
    Merges two subnetworks evaluated at the same input, as g_1(x) + g_2(x) or g_1(x) - g_2(x).
    Both carry the constant L_{g_1|c} + L_{g_2|c}.
    """

    def __init__(self, module, factory, **kwargs):
        super().__init__(module, factory, **kwargs)

        self.bound_networks = nn.ModuleList([
            factory.build(module.network1), factory.build(module.network2),
        ])

    def global_lipschitz(self):
        return sum(bound_module.global_lipschitz() for bound_module in self.bound_networks)

    def _local_lipschitz(self, c):
        return sum(bound_module.local_lipschitz(c) for bound_module in self.bound_networks)


class BoundAdd(BoundMerge):
    pass


class BoundSub(BoundMerge):
    pass


class BoundVectorMerge(BoundModule):
    """
    Splits its input in half and merges the two halves, as (x_1, x_2) -> x_1 +/- x_2. Both are
    the linear map with matrix (I, +/-I), of spectral norm sqrt(2).
    """

    def global_lipschitz(self):
        return torch.tensor(2.0).sqrt()


class BoundVectorAdd(BoundVectorMerge):
    pass


class BoundVectorSub(BoundVectorMerge):
    pass
