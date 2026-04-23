"""PyTorch wrappers for perturbed GTEP optimization layers."""

from __future__ import annotations

import numpy as np
import torch

from .data import GtepData
from .probabilistic_layer import estimate_additive_jacobian


class AdditivePerturbedGtepFunction(torch.autograd.Function):
    """Autograd function for an additive perturbed GTEP oracle."""

    @staticmethod
    def forward(
        ctx,
        theta: torch.Tensor,
        data: GtepData,
        n_samples: int,
        epsilon: float,
        seed: int,
        solver_name: str | None,
    ) -> torch.Tensor:
        theta_np = theta.detach().cpu().double().numpy()
        result = estimate_additive_jacobian(
            data,
            theta_np,
            n_samples=n_samples,
            epsilon=epsilon,
            relative_scale=True,
            seed=seed,
            solver_name=solver_name,
        )
        jacobian = torch.as_tensor(result.jacobian, dtype=theta.dtype, device=theta.device)
        ctx.save_for_backward(jacobian)
        return torch.as_tensor(result.expected_solution, dtype=theta.dtype, device=theta.device)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (jacobian,) = ctx.saved_tensors
        grad_theta = grad_output @ jacobian
        return grad_theta, None, None, None, None, None


class AdditivePerturbedGtepLayer(torch.nn.Module):
    """Module wrapper around :class:`AdditivePerturbedGtepFunction`."""

    def __init__(
        self,
        *,
        n_samples: int = 4,
        epsilon: float = 0.05,
        seed: int = 0,
        solver_name: str | None = None,
    ) -> None:
        super().__init__()
        self.n_samples = n_samples
        self.epsilon = epsilon
        self.seed = seed
        self.solver_name = solver_name
        self._calls = 0

    def forward(self, theta: torch.Tensor, data: GtepData) -> torch.Tensor:
        seed = self.seed + self._calls
        self._calls += 1
        return AdditivePerturbedGtepFunction.apply(
            theta,
            data,
            self.n_samples,
            self.epsilon,
            seed,
            self.solver_name,
        )


class FeatureToTheta(torch.nn.Module):
    """Small positive model mapping synthetic features to investment costs."""

    def __init__(
        self,
        *,
        n_features: int,
        nominal_theta: np.ndarray,
        min_multiplier: float = 0.25,
        max_multiplier: float = 4.0,
    ) -> None:
        super().__init__()
        nominal = torch.as_tensor(nominal_theta, dtype=torch.float64)
        self.register_buffer("nominal_theta", nominal)
        self.linear = torch.nn.Linear(n_features, nominal.numel(), bias=False, dtype=torch.float64)
        torch.nn.init.zeros_(self.linear.weight)
        self.log_min = float(np.log(min_multiplier))
        self.log_max = float(np.log(max_multiplier))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        log_multiplier = torch.clamp(self.linear(features), self.log_min, self.log_max)
        return self.nominal_theta * torch.exp(log_multiplier)
