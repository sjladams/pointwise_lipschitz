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
    def lipschitz(self) -> torch.Tensor:
        """
        Returns the Lipschitz constant of this module.
        """
        raise NotImplementedError()

    def pointwise_lipschitz(self, c: torch.Tensor) -> torch.Tensor:
        """
        Returns the point-wise Lipschitz constant of this module at c, clamped to the ordinary
        Lipschitz constant. The ordinary constant is itself always a valid, if generally looser,
        point-wise bound, so clamping to it can only tighten the result, never invalidate it.

        Subclasses implement _pointwise_lipschitz() rather than overriding this method, so they
        get the clamp for free instead of every implementation repeating it.
        """
        return torch.minimum(self._pointwise_lipschitz(c), self.lipschitz())

    def _pointwise_lipschitz(self, c: torch.Tensor) -> torch.Tensor:
        """
        Computes the point-wise Lipschitz constant of this module at c, without clamping to the
        ordinary one. Override this to implement a module's point-wise bound.
        """
        return torch.ones(c.size(0), device=c.device, dtype=c.dtype) * self.lipschitz()
