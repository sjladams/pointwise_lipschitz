import torch
import numpy as np

from bound_propagation.activation import bisection, SigmoidTangentBisectionStrategy

from .general import BoundModule, elementwise_max


class BoundReLU(BoundModule):
    def global_lipschitz(self):
        return torch.tensor(1.0)


class BoundSigmoid(BoundModule):
    def __init__(self, module, factory, **kwargs):
        super().__init__(module, factory, **kwargs)

        self.tangent_strategy = kwargs.get('sigmoid_tangent_strategy', SigmoidTangentBisectionStrategy())

    def global_lipschitz(self):
        return torch.tensor(0.25)

    def derivative(self, x):
        return torch.sigmoid(x) * (1 - torch.sigmoid(x))

    def tangent_bracket(self, c_abs: torch.Tensor) -> torch.Tensor:
        """
        Returns b >= 0 enclosing the tangency point of the difference quotient at c: it lies in
        [-b, 0] for c > 0, and in [0, b] for c < 0, where c_abs = |c|.

        The trivial choice b = |c| is valid but wasteful, since the tangency point sits at
        roughly -log(1 + |c|). As the bisection runs a fixed number of iterations, the width of
        the initial bracket carries straight through to the tightness of the returned bound.
        """
        return torch.minimum(c_abs, torch.log1p(c_abs) + 2.0)

    def _local_lipschitz(self, c):
        L_elements = torch.zeros_like(c)

        is_negative = c < 0
        is_zero = c == 0
        is_positive = c > 0

        if is_zero.any():
            # The bracket collapses to a point at c = 0, where the difference quotient is 0/0.
            # There the supremum is attained at c itself, with q(c) = sigma'(c).
            L_elements[is_zero] = self.derivative(c[is_zero]).abs()

        if is_negative.any():
            c_negative = c[is_negative]
            d = self.tangent_strategy.upper_tangent(self, c_negative, self.tangent_bracket(-c_negative))
            L_elements[is_negative] = self.derivative(d).abs()

        if is_positive.any():
            c_positive = c[is_positive]
            d = self.tangent_strategy.lower_tangent(self, -self.tangent_bracket(c_positive), c_positive)
            L_elements[is_positive] = self.derivative(d).abs()

        return elementwise_max(L_elements)


class BoundTanh(BoundSigmoid):
    def derivative(self, x):
        return 1 - torch.tanh(x) ** 2

    def global_lipschitz(self):
        return torch.tensor(1.0)

    def tangent_bracket(self, c_abs: torch.Tensor) -> torch.Tensor:
        # tanh(x) = 2 * sigmoid(2x) - 1, so the tangency point at c is half the one of the
        # sigmoid at 2c.
        return torch.minimum(c_abs, 0.5 * (torch.log1p(2.0 * c_abs) + 2.0))


def sine_regimes(point, period, zero_increasing):
    zero_shifted = point - zero_increasing
    shift = torch.div(zero_shifted, period, rounding_mode='floor') * period
    shifted = zero_shifted - shift
    phase1 = shifted < (1/4) * period
    phase2 = (shifted >= (1/4) * period) & (shifted < (1/2) * period)
    phase3 = (shifted >= (1/2) * period) & (shifted < (3/4) * period)
    phase4 = shifted >= (3/4) * period
    return phase1, phase2, phase3, phase4


class SinTangentBisectionStrategy:
    def increasing_upper_tangent(self, bound_module, lower, upper):
        lower_act = bound_module(lower)

        def f_upper(d: torch.Tensor) -> torch.Tensor:
            a_slope = (bound_module(d) - lower_act) / (d - lower)
            a_derivative = bound_module.derivative(d)
            return a_slope - a_derivative

        # Bisection will return left and right bounds for d s.t. f_upper(d) is zero
        # Derivative of left bound will over-approximate the slope - hence a true bound
        bisection_lower = lower + bound_module.period / 4 - torch.remainder(lower - bound_module.zero_increasing, bound_module.period / 4)
        d_upper, _ = bisection(bisection_lower, upper, f_upper)
        return d_upper

    def increasing_lower_tangent(self, bound_module, lower, upper):
        upper_act = bound_module(upper)

        def f_lower(d: torch.Tensor) -> torch.Tensor:
            a_slope = (upper_act - bound_module(d)) / (upper - d)
            a_derivative = bound_module.derivative(d)
            return a_derivative - a_slope

        # Bisection will return left and right bounds for d s.t. f_lower(d) is zero
        # Derivative of right bound will over-approximate the slope - hence a true bound
        bisection_upper = upper - torch.remainder(upper - bound_module.zero_increasing, bound_module.period / 4)
        _, d_lower = bisection(lower, bisection_upper, f_lower)
        return d_lower

    def decreasing_upper_tangent(self, bound_module, lower, upper):
        upper_act = bound_module(upper)

        def f_upper(d: torch.Tensor) -> torch.Tensor:
            a_slope = (upper_act - bound_module(d)) / (upper - d)
            a_derivative = bound_module.derivative(d)
            return a_slope - a_derivative

        # Bisection will return left and right bounds for d s.t. f_upper(d) is zero
        # Derivative of right bound will over-approximate the slope - hence a true bound
        bisection_upper = upper - torch.remainder(upper - bound_module.zero_increasing, bound_module.period / 4)
        _, d_upper = bisection(lower, bisection_upper, f_upper)
        return d_upper

    def decreasing_lower_tangent(self, bound_module, lower, upper):
        lower_act = bound_module(lower)

        def f_lower(d: torch.Tensor) -> torch.Tensor:
            a_slope = (bound_module(d) - lower_act) / (d - lower)
            a_derivative = bound_module.derivative(d)
            return a_derivative - a_slope

        # Bisection will return left and right bounds for d s.t. f_lower(d) is zero
        # Derivative of left bound will over-approximate the slope - hence a true bound
        bisection_lower = lower + bound_module.period / 4 - torch.remainder(lower - bound_module.zero_increasing, bound_module.period / 4)
        d_lower, _ = bisection(bisection_lower, upper, f_lower)
        return d_lower
    

class BoundSin(BoundModule):
    period = 2 * np.pi
    zero_increasing = 0

    def __init__(self, module, factory, **kwargs):
        super().__init__(module, factory, **kwargs)

        self.tangent_strategy = kwargs.get('sin_tangent_strategy', SinTangentBisectionStrategy())

    def global_lipschitz(self):
        return torch.tensor(1.0)

    def derivative(self, x):
        return torch.cos(x)

    def _local_lipschitz(self, c):
        L_elements = torch.zeros_like(c)

        phase1, phase2, phase3, phase4 = sine_regimes(c, self.period, self.zero_increasing)

        if phase1.any():
            lower = c - self.period / 4 - torch.remainder(c - self.zero_increasing, self.period / 4)
            d = self.tangent_strategy.increasing_lower_tangent(self, lower[phase1], c[phase1])
            L_elements[phase1] = self.derivative(d).abs()

        if phase2.any():
            upper = c + self.period / 2 - torch.remainder(c - self.zero_increasing, self.period / 4)
            d = self.tangent_strategy.decreasing_lower_tangent(self, c[phase2], upper[phase2])
            L_elements[phase2] = self.derivative(d).abs()

        if phase3.any():
            lower = c - self.period / 4 - torch.remainder(c - self.zero_increasing, self.period / 4)
            d = self.tangent_strategy.decreasing_upper_tangent(self, lower[phase3], c[phase3])
            L_elements[phase3] = self.derivative(d).abs()

        if phase4.any():
            upper = c + self.period / 2 - torch.remainder(c - self.zero_increasing, self.period / 4)
            d = self.tangent_strategy.increasing_upper_tangent(self, c[phase4], upper[phase4])
            L_elements[phase4] = self.derivative(d).abs()

        return elementwise_max(L_elements)


class BoundCos(BoundSin):
    period = 2 * np.pi
    zero_increasing = -np.pi / 2

    def derivative(self, x):
        return -x.sin()