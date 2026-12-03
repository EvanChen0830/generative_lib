"""Numerical and sampling tests for flow matching."""

import torch
import torch.nn as nn

from generative_lib.flow_matching.method.flow_matching import FlowMatching
from generative_lib.flow_matching.sampler.base import BaseFlowMatchingSampler


class ZeroVelocity(nn.Module):
    """A velocity model that leaves the ODE state unchanged."""

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns a zero velocity with the input shape."""
        del t, condition
        return torch.zeros_like(x)


def test_sigma_min_path_and_velocity_are_consistent() -> None:
    """The analytic velocity equals the finite difference of the FM path."""
    method = FlowMatching(sigma_min=0.2)
    x_0 = torch.tensor([[1.0, -2.0]])
    x_1 = torch.tensor([[3.0, 4.0]])
    t_0 = torch.tensor([0.25])
    t_1 = torch.tensor([0.75])

    path_delta = method.interpolate(x_0, x_1, t_1) - method.interpolate(x_0, x_1, t_0)
    expected_delta = (t_1 - t_0).view(-1, 1) * method.target_velocity(x_0, x_1)

    torch.testing.assert_close(path_delta, expected_delta)
    torch.testing.assert_close(method.interpolate(x_0, x_1, torch.zeros(1)), x_0)
    torch.testing.assert_close(method.interpolate(x_0, x_1, torch.ones(1)), x_1 + 0.2 * x_0)


def test_flow_sampler_integrates_on_the_requested_device() -> None:
    """Zero velocity produces the seeded Gaussian source without gradients."""
    method = FlowMatching()
    sampler = BaseFlowMatchingSampler(method, ZeroVelocity(), device="cpu", steps=4)

    torch.manual_seed(7)
    expected = torch.randn(3, 2)
    torch.manual_seed(7)
    samples = sampler.sample(num_samples=3, shape=[2])

    torch.testing.assert_close(samples, expected)
    assert not samples.requires_grad


class GaussianVelocityOracle(nn.Module):
    """Exact marginal velocity E[x_1 - x_0 | x_t] of the linear path (sigma_min = 0) for data ~ N(mean, std^2)."""

    def __init__(self, mean: float, std: float) -> None:
        """Initializes the oracle."""
        super().__init__()
        self.mean, self.std = mean, std

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns mean + Cov(x_1 - x_0, x_t) / Var(x_t) * (x - t * mean)."""
        del condition
        t = t.view(-1, *([1] * (x.ndim - 1)))
        var = (1 - t) ** 2 + t**2 * self.std**2
        return self.mean + (t * self.std**2 - (1 - t)) / var * (x - t * self.mean)


def test_flow_sampler_with_exact_velocity_recovers_gaussian_data() -> None:
    """Euler integration of the exact velocity converges to the data distribution."""
    torch.manual_seed(0)
    sampler = BaseFlowMatchingSampler(FlowMatching(), GaussianVelocityOracle(2.0, 0.5), device="cpu", steps=200)

    samples = sampler.sample(num_samples=50000, shape=[1])

    assert abs(float(samples.mean()) - 2.0) < 0.01
    assert abs(float(samples.std()) - 0.5) < 0.01
