import torch
import numpy as np
import matplotlib.pyplot as plt
from torch import nn

from pointwise_lipschitz import BoundModelFactory, Sin, Cos, Clamp


@torch.no_grad()
def plot_bound(factory, net, c, x_min, x_max):
    bound_net = factory.build(net)

    c = torch.as_tensor(c).view(1, 1)
    x = torch.linspace(x_min, x_max, 500).view(-1, 1)

    f_c = net(c)
    f_x = net(x)

    local_lip = bound_net.local_lipschitz(c)
    global_lip = bound_net.global_lipschitz()

    z = (x - c).square().view(-1)
    y = (f_x - f_c).square().view(-1)
    y_local_lip = local_lip.square() * z
    y_global_lip = global_lip.square() * z

    _, ax = plt.subplots()
    ax.plot(z, y, label=r"$|f(x) - f(c)|^2$")
    ax.plot(z, y_local_lip, label="Local")
    ax.plot(z, y_global_lip, label="Global")

    ax.set_title(f"{type(net).__name__}, c = {c.item():.3f}")
    ax.set_xlabel(r"$|x - c|^2$")
    ax.set_ylabel(r"$|f(x) - f(c)|^2$")

    y_min, y_max = y.min().item(), y.max().item()
    ax.set_ylim(y_min - abs(y_min) * 0.05, y_max + abs(y_max) * 0.05)
    ax.legend()
    plt.show()


if __name__ == "__main__":
    torch.manual_seed(0)

    factory = BoundModelFactory()

    settings = [
        (nn.ReLU(), -1.0, [-3.0, 3.0]),
        (nn.ReLU(), 0.0, [-3.0, 3.0]),
        (nn.Sigmoid(), 0.0, [-6.0, 6.0]),
        (nn.Sigmoid(), 2.5, [-3.5, 8.5]),
        (nn.Tanh(), 0.0, [-6.0, 6.0]),
        (nn.Tanh(), -1.7, [-7.7, 4.3]),
        # Phase-boundary cases for Sin/Cos, where the bisection bracket is tightest.
        (Sin(), 0.49 * np.pi, [-0.49 * np.pi, 1.49 * np.pi]),
        (Sin(), 0.51 * np.pi, [-0.51 * np.pi, 1.51 * np.pi]),
        (Sin(), 1.49 * np.pi, [-1.49 * np.pi, 0.49 * np.pi]),
        (Sin(), 1.51 * np.pi, [-1.51 * np.pi, 0.51 * np.pi]),
        (Sin(), 0.49 * np.pi + 2 * np.pi, [0.0, 2 * np.pi]),
        (Cos(), 0.49 * np.pi, [-0.49 * np.pi, 1.49 * np.pi]),
        # Two-sided clamp: interior, on each flat side, and centered on a flat side.
        (Clamp(-1, 1), 0.0, [-3.0, 3.0]),
        (Clamp(-1, 1), 1.0, [-3.0, 3.0]),
        (Clamp(-1, 1), 2.0, [-3.0, 3.0]),
        # One-sided clamp.
        (Clamp(min=-1.0), -2.0, [-4.0, 4.0]),
        (Clamp(max=1.0), 2.0, [-4.0, 4.0]),
    ]

    for (net, c, xlim) in settings:
        plot_bound(factory, net, c, xlim[0], xlim[1])
