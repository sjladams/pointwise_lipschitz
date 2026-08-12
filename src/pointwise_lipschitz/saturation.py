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
            # The masks are indexed before dividing, as the denominators vanish elsewhere. They
            # overlap only where min and max coincide, which is excluded to avoid a 0/0 there.
            span = self.module.max - self.module.min
            only_lower, only_upper = flat_lower & ~flat_upper, flat_upper & ~flat_lower

            if only_lower.any():
                L_elements[only_lower] = span / (self.module.max - c[only_lower])

            if only_upper.any():
                L_elements[only_upper] = span / (c[only_upper] - self.module.min)

        return elementwise_max(L_elements)
