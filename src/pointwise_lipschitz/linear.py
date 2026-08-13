import torch

from .general import BoundModule


class BoundLinear(BoundModule):
    def lipschitz(self):
        return torch.linalg.matrix_norm(self.module.weight, ord=2)
