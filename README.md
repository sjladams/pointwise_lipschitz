# pointwise_lipschitz

Point-wise local Lipschitz constants for PyTorch modules.

Given a function `f`, a center point `c`, and a region `X`, the point-wise local Lipschitz
constant `α` is the tightest bound satisfying

```
sup_{x ≠ c, x ∈ X} ||f(x) - f(c)|| / ||x - c|| ≤ α
```

Unlike an ordinary (global) Lipschitz constant, `α` is tailored to `c`: it can be much tighter
near points where `f` is locally flat, while still holding uniformly over `X`. The package
computes `α` by exploiting the compositional structure of `f` — decomposing it into the standard
layers of a `torch.nn.Module` graph (linear layers, activations, residual/parallel branches, ...)
and combining closed-form point-wise bounds for each piece.

The full theoretical development — the composition rules and the closed-form scalar bounds
behind them — is in [`paper.tex`](paper.tex) ([PDF](paper.pdf)). This README covers usage; for
the "why", read the paper.

## Installation

```bash
pip install -e .
```

## Usage

```python
import torch
from torch import nn
from pointwise_lipschitz import BoundModelFactory, Sin

net = nn.Sequential(
    nn.Linear(3, 5),
    Sin(),
    nn.Linear(5, 4),
    nn.Tanh(),
    nn.Linear(4, 2),
)

factory = BoundModelFactory()
bound_net = factory.build(net)

c = torch.randn(1, 3)
pointwise_lip = bound_net.pointwise_lipschitz(c)  # point-wise constant at c
lip = bound_net.lipschitz()                       # ordinary Lipschitz constant, for reference
```

`BoundModelFactory` walks an `nn.Module` and recursively wraps each submodule in a matching
`Bound<X>` counterpart, mirroring the structure of the original network. Support for a new layer
type can be registered with `factory.register(original_class, bound_class)`. See
[`examples/`](examples) for more.

## Relation to `bound_propagation`

This package uses [`bound_propagation`](https://github.com/Zinoex/bound_propagation) as a
dependency, both for its module wrappers used to express network structure (e.g. `Sin`, `Cos`,
`Parallel`, `Add`, `Clamp`) and as the model for its own factory/visitor architecture: a
`BoundModelFactory` builds a parallel `Bound<X>` module graph that mirrors the original
`nn.Module`, the same pattern `bound_propagation` uses to propagate bounds. The two packages
solve different problems — `bound_propagation` propagates bounds over an interval, this package
computes a Lipschitz constant local to a single center point — and this package's `Bound<X>`
classes and closed-form results are original, developed in [`paper.tex`](paper.tex).

## Development

The package lives in [`src/pointwise_lipschitz`](src/pointwise_lipschitz). Tests are in
[`tests/`](tests) and run with `pytest`.
