import torch
from torch import nn

from pointwise_lipschitz import BoundModelFactory, Sin


@torch.no_grad()
def report(factory, net, c):
    bound_net = factory.build(net)

    local_lip = bound_net.local_lipschitz(c)
    global_lip = bound_net.global_lipschitz()

    print(f"{type(net).__name__:<12} c = {c.squeeze(0).tolist()}")
    print(f"  local  Lipschitz: {local_lip.item():.4f}")
    print(f"  global Lipschitz: {global_lip.item():.4f}")


if __name__ == "__main__":
    torch.manual_seed(0)

    factory = BoundModelFactory()

    # A composed network: each Bound<X> only needs to know its own closed-form bound, and the
    # factory combines them through the same nn.Sequential/nn.Module structure as the network
    # itself. The local bound at c is tighter than the global one whenever c sits away from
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
