import abc

import torch
from torch import nn


def elementwise_max(L_elements: torch.Tensor) -> torch.Tensor:
    """
    Reduces per-element point-wise constants to one constant per center point, by taking the
    maximum over every feature dimension.
    """
    return L_elements.reshape(L_elements.size(0), -1).max(dim=-1).values


class BoundModule(nn.Module, abc.ABC):
    """
    Wraps an nn.Module to compute its point-wise Lipschitz constant at a center point c,
    alongside the forward value f(c) needed to propagate the center through a composition.

    Center points carry a leading batch dimension; every remaining dimension is a feature
    dimension. A point-wise constant is therefore a tensor of shape (batch,), one constant
    per center point.
    """

    def __init__(self, module, factory, **kwargs):
        super().__init__()
        self.module = module

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    @abc.abstractmethod
    def global_lipschitz(self) -> torch.Tensor:
        """
        Returns the Lipschitz constant of this module.
        """
        raise NotImplementedError()

    def local_lipschitz(self, c: torch.Tensor) -> torch.Tensor:
        """
        Returns the point-wise Lipschitz constant of this module at c, clamped to the global
        Lipschitz constant. The global constant is itself always a valid, if generally looser,
        local bound, so clamping to it can only tighten the result, never invalidate it.

        Subclasses implement _local_lipschitz() rather than overriding this method, so they get
        the clamp for free instead of every implementation repeating it.
        """
        return torch.minimum(self._local_lipschitz(c), self.global_lipschitz())

    def _local_lipschitz(self, c: torch.Tensor) -> torch.Tensor:
        """
        Computes the point-wise Lipschitz constant of this module at c, without clamping to the
        global one. Override this to implement a module's local bound.
        """
        return torch.ones(c.size(0), device=c.device, dtype=c.dtype) * self.global_lipschitz()
