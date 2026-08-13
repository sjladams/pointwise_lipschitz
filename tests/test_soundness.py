import numpy as np
import pytest
import torch
from torch import nn

from bound_propagation import Sin, Cos, Parallel, Add, VectorAdd, Sub, VectorSub, Clamp

from pointwise_lipschitz import BoundModelFactory
from pointwise_lipschitz.general import BoundModule


@torch.no_grad()
def assert_pointwise_lipschitz_sound(
    bound_net: BoundModule, net: torch.nn.Module, c: torch.Tensor, x: torch.Tensor, atol: float = 1e-5,
) -> None:
    """
    Asserts the two defining properties of a point-wise Lipschitz bound: that it does not exceed
    the ordinary one, and that ||f(x) - f(c)||^2 <= pointwise_lipschitz(c)^2 * ||x - c||^2 for
    every candidate x. Comparing squared norms avoids a division by zero at x == c.

    c and x may differ in batch size, e.g. one center against many candidates, since they only
    need to broadcast against each other.
    """
    pointwise_lip = bound_net.pointwise_lipschitz(c)
    lip = bound_net.lipschitz()
    assert (pointwise_lip <= lip + atol).all(), (
        f"point-wise Lipschitz constant {pointwise_lip.max().item()} exceeds the ordinary one {lip.item()}"
    )

    f_c = net(c)
    f_x = net(x)

    z = (x - c).flatten(1).square().sum(-1)
    y = (f_x - f_c).flatten(1).square().sum(-1)

    violation = y - pointwise_lip.square() * z
    assert (violation <= atol).all(), f"soundness violated by up to {violation.max().item()}"


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


@pytest.fixture
def factory():
    return BoundModelFactory()


def linspace_candidates(c: torch.Tensor, x_min: float, x_max: float, n: int = 500) -> torch.Tensor:
    return torch.linspace(x_min, x_max, n).view(-1, 1)


def box_candidates(c: torch.Tensor, radius: float = 3.0, n: int = 500) -> torch.Tensor:
    return c[0] + (torch.rand(n, *c.shape[1:]) * 2 - 1) * radius


# Sin/Cos are checked densely around each phase boundary of their bisection-based bound, since
# that is where an off-by-one in the bracket is most likely to surface.
SINE_CASES = [
    (Sin(), 0.49 * np.pi, [-0.49 * np.pi, 1.49 * np.pi]),
    (Sin(), 0.51 * np.pi, [-0.51 * np.pi, 1.51 * np.pi]),
    (Sin(), 1.49 * np.pi, [-1.49 * np.pi, 0.49 * np.pi]),
    (Sin(), 1.51 * np.pi, [-1.51 * np.pi, 0.51 * np.pi]),
    (Sin(), 0.49 * np.pi + 2 * np.pi, [0.0, 2 * np.pi]),
    (Cos(), 0.49 * np.pi, [-0.49 * np.pi, 1.49 * np.pi]),
    (Cos(), 0.51 * np.pi, [-0.51 * np.pi, 1.51 * np.pi]),
]


@pytest.mark.parametrize("net,c,xlim", SINE_CASES)
def test_sin_cos_phase_boundaries(factory, net, c, xlim):
    bound_net = factory.build(net)
    c = torch.as_tensor(c).view(1, 1)
    x = linspace_candidates(c, xlim[0], xlim[1])
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)


@pytest.mark.parametrize("net,c", [
    (nn.ReLU(), 0.0),
    (nn.ReLU(), -1.3),
    (nn.Sigmoid(), 0.0),
    (nn.Sigmoid(), 2.5),
    (nn.Sigmoid(), -2.5),
    (nn.Tanh(), 0.0),
    (nn.Tanh(), 1.7),
    (nn.Tanh(), -1.7),
])
def test_pointwise_activations(factory, net, c):
    bound_net = factory.build(net)
    c = torch.as_tensor(c).view(1, 1)
    x = linspace_candidates(c, c.item() - 5.0, c.item() + 5.0)
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)


@pytest.mark.parametrize("min,max,c", [
    (-1.0, 1.0, 0.0),
    (-1.0, 1.0, 1.0),
    (-1.0, 1.0, -1.0),
    (-1.0, 1.0, 0.6),
    (-1.0, None, -1.0),
    (None, 1.0, 1.0),
])
def test_clamp(factory, min, max, c):
    net = Clamp(min=min, max=max)
    bound_net = factory.build(net)
    c = torch.as_tensor(c).view(1, 1)
    x = linspace_candidates(c, -3.0, 3.0)
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)


def test_linear(factory):
    net = nn.Linear(4, 3)
    bound_net = factory.build(net)
    c = torch.randn(1, 4)
    x = box_candidates(c)
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)


def test_sequential(factory):
    net = nn.Sequential(nn.Linear(4, 5), Sin(), nn.Linear(5, 2), nn.Tanh())
    bound_net = factory.build(net)
    c = torch.randn(1, 4)
    x = box_candidates(c)
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)


def test_parallel_without_split(factory):
    net = Parallel(nn.Linear(3, 2), nn.Sequential(nn.Linear(3, 4), nn.ReLU()))
    bound_net = factory.build(net)
    c = torch.randn(1, 3)
    x = box_candidates(c)
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)


def test_parallel_with_split(factory):
    net = Parallel(nn.Linear(2, 2), nn.Sequential(nn.Linear(2, 2), nn.ReLU()), split_size=2)
    bound_net = factory.build(net)
    c = torch.randn(1, 4)
    x = box_candidates(c)
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)


@pytest.mark.parametrize("cls", [Add, Sub])
def test_bivariate_merge(factory, cls):
    net = cls(nn.Linear(3, 2), nn.Sequential(nn.Linear(3, 2), nn.Tanh()))
    bound_net = factory.build(net)
    c = torch.randn(1, 3)
    x = box_candidates(c)
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)


@pytest.mark.parametrize("cls", [VectorAdd, VectorSub])
def test_vector_merge(factory, cls):
    net = cls()
    bound_net = factory.build(net)
    c = torch.randn(1, 4)
    x = box_candidates(c)
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)


def test_batched_centers(factory):
    net = nn.Sequential(nn.Linear(3, 4), Sin(), nn.Linear(4, 2))
    bound_net = factory.build(net)
    c = torch.randn(8, 3)
    x = c + (torch.rand_like(c) * 2 - 1) * 0.5
    assert_pointwise_lipschitz_sound(bound_net, net, c, x)
