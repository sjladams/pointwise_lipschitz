import torch

from .general import BoundModule


class BoundLinear(BoundModule):
    def global_lipschitz(self):
        return torch.linalg.matrix_norm(self.module.weight, ord=2)
