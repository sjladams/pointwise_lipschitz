import torch
from torch import nn

from pointwise_lipschitz import BoundModelFactory, Sin


@torch.no_grad()
def report(factory, net, c):
    bound_net = factory.build(net)

    pointwise_lip = bound_net.pointwise_lipschitz(c)
    lip = bound_net.lipschitz()

    print(f"{type(net).__name__:<12} c = {c.squeeze(0).tolist()}")
    print(f"  point-wise Lipschitz: {pointwise_lip.item():.4f}")
    print(f"  ordinary   Lipschitz: {lip.item():.4f}")


if __name__ == "__main__":
    torch.manual_seed(0)

    factory = BoundModelFactory()

    # A composed network: each Bound<X> only needs to know its own closed-form bound, and the
    # factory combines them through the same nn.Sequential/nn.Module structure as the network
    # itself. The point-wise bound at c is tighter than the ordinary one whenever c sits away from
    # each layer's worst-case slope.
    net = nn.Sequential(
        nn.Linear(3, 5),
        Sin(),
        nn.Linear(5, 4),
        nn.Tanh(),
        nn.Linear(4, 2),
    )

    for c in [torch.zeros(1, 3), torch.randn(1, 3), 5.0 * torch.randn(1, 3)]:
        report(factory, net, c)
