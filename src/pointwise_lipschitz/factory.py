from torch import nn
from bound_propagation import Sin, Cos, Parallel, Add, VectorAdd, Sub, VectorSub, Clamp

from .activation import BoundReLU, BoundSigmoid, BoundTanh, BoundSin, BoundCos
from .linear import BoundLinear
from .sequential import BoundSequential
from .parallel import BoundParallel
from .bivariate import BoundAdd, BoundVectorAdd, BoundSub, BoundVectorSub
from .saturation import BoundClamp


class BoundModelFactory:
    """
    Factory + visitor pattern to construct the Lipschitz module graph recursively, mirroring
    the structure of an arbitrary nn.Module. New layer types can be added via register().
    """

    def __init__(self, **kwargs):
        self.class_mapping = [
            (nn.Sequential, BoundSequential),
            (nn.Linear, BoundLinear),
            (nn.ReLU, BoundReLU), (nn.Sigmoid, BoundSigmoid), (nn.Tanh, BoundTanh),
            (Sin, BoundSin), (Cos, BoundCos),
            (Parallel, BoundParallel),
            (Add, BoundAdd), (VectorAdd, BoundVectorAdd), (Sub, BoundSub), (VectorSub, BoundVectorSub),
            (Clamp, BoundClamp),
        ]

        self.kwargs = kwargs

    def register(self, original_class, bound_class):
        self.class_mapping.insert(0, (original_class, bound_class))

    def build(self, module):
        for orig_class, bound_class in self.class_mapping:
            if isinstance(module, orig_class):
                return bound_class(module, self, **self.kwargs)

        raise NotImplementedError(f'Module type not supported - add a BoundModule for {type(module)}')
