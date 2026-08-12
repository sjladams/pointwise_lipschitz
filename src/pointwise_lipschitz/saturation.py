from typing import Optional, Union

import torch
from torch import Tensor

from .general import BoundModule, elementwise_max


def regimes(c, min: Optional[Union[Tensor, float]], max: Optional[Union[Tensor, float]]):
    flat_lower = torch.full_like(c, False, dtype=torch.bool)
    slope = torch.full_like(c, False, dtype=torch.bool)
    flat_upper = torch.full_like(c, False, dtype=torch.bool)

    if min is not None:
        flat_lower |= c <= min
    else:
        slope |= c < max

    if max is not None:
        flat_upper |= c >= max
    else:
        slope |= c > min

    if min is not None and max is not None:
        slope |= (c > min) & (c < max)

    return flat_lower, slope, flat_upper


class BoundClamp(BoundModule):
    def global_lipschitz(self):
        return torch.tensor(1.)

    def _local_lipschitz(self, c):
        """
        On the slope, and on a flat regime whose opposite side is unbounded, the difference
        quotient has supremum 1. On a flat regime facing a second, opposite saturation, the
        chord from (c, clamp(c)) to the far corner is the steepest one, which is tighter.
        """
        L_elements = torch.ones_like(c)

        flat_lower, _, flat_upper = regimes(c, self.module.min, self.module.max)

        if self.module.min is not None and self.module.max is not None:
            # min/max are broadcast to c's shape so that indexing them with the same boolean
            # masks used on c and L_elements is valid, whether min/max are floats or tensors.
            min_ = torch.broadcast_to(torch.as_tensor(self.module.min, dtype=c.dtype, device=c.device), c.shape)
            max_ = torch.broadcast_to(torch.as_tensor(self.module.max, dtype=c.dtype, device=c.device), c.shape)

            # The masks are indexed before dividing, as the denominators vanish elsewhere. They
            # overlap only where min and max coincide, which is excluded to avoid a 0/0 there.
            span = max_ - min_
            only_lower, only_upper = flat_lower & ~flat_upper, flat_upper & ~flat_lower

            if only_lower.any():
                L_elements[only_lower] = span[only_lower] / (max_[only_lower] - c[only_lower])

            if only_upper.any():
                L_elements[only_upper] = span[only_upper] / (c[only_upper] - min_[only_upper])

        assert (L_elements > 0).all(), "L_elements must be positive; check that module.min <= module.max"

        return elementwise_max(L_elements)
