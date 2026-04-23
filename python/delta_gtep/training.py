"""Learning-by-experience loop for the probabilistic GTEP layer."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .data import GtepData
from .probabilistic_layer import investment_cost_vector, solve_oracle


@dataclass(frozen=True)
class TrainingStep:
    iteration: int
    deterministic_true_cost: float
    sample_mean_true_cost: float
    sample_best_true_cost: float
    sample_std_true_cost: float
    theta: np.ndarray


@dataclass(frozen=True)
class TrainingResult:
    theta_names: tuple[str, ...]
    nominal_theta: np.ndarray
    initial_theta: np.ndarray
    final_theta: np.ndarray
    history: tuple[TrainingStep, ...]


def train_surrogate_theta(
    data: GtepData,
    *,
    iterations: int,
    samples_per_iteration: int,
    noise_scale: float,
    learning_rate: float,
    seed: int = 0,
    init_noise_scale: float = 0.0,
    min_multiplier: float = 0.25,
    max_multiplier: float = 4.0,
    l2_anchor: float = 0.02,
    solver_name: str | None = None,
) -> TrainingResult:
    """Optimize surrogate investment costs using black-box perturbation feedback.

    The learned parameters are log multipliers on top of the nominal investment
    cost vector. At each step, the current theta is lognormally perturbed, the
    MILP oracle is solved, and true total costs are used in an evolution-strategy
    gradient estimator.
    """

    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if samples_per_iteration <= 1:
        raise ValueError("samples_per_iteration must be greater than 1")
    if noise_scale <= 0:
        raise ValueError("noise_scale must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if init_noise_scale < 0:
        raise ValueError("init_noise_scale must be non-negative")
    if not 0 < min_multiplier <= max_multiplier:
        raise ValueError("multipliers must satisfy 0 < min <= max")

    base_theta = investment_cost_vector(data)
    rng = np.random.default_rng(seed)
    history: list[TrainingStep] = []
    log_min = np.log(min_multiplier)
    log_max = np.log(max_multiplier)
    log_multiplier = np.clip(
        init_noise_scale * rng.normal(size=base_theta.values.shape),
        log_min,
        log_max,
    )
    initial_theta = base_theta.values * np.exp(log_multiplier)

    for iteration in range(iterations + 1):
        theta = base_theta.values * np.exp(log_multiplier)
        deterministic = solve_oracle(data, theta, solver_name=solver_name)

        if iteration == iterations:
            history.append(
                TrainingStep(
                    iteration=iteration,
                    deterministic_true_cost=deterministic.true_total_cost,
                    sample_mean_true_cost=float("nan"),
                    sample_best_true_cost=float("nan"),
                    sample_std_true_cost=float("nan"),
                    theta=theta.copy(),
                )
            )
            break

        noise = rng.normal(size=(samples_per_iteration, base_theta.values.size))
        sample_costs = np.empty(samples_per_iteration, dtype=float)
        for sample_index in range(samples_per_iteration):
            sampled_theta = base_theta.values * np.exp(
                log_multiplier
                + noise_scale * noise[sample_index]
                - 0.5 * noise_scale**2
            )
            sample = solve_oracle(data, sampled_theta, solver_name=solver_name)
            sample_costs[sample_index] = sample.true_total_cost

        centered_costs = sample_costs - sample_costs.mean()
        cost_std = sample_costs.std()
        if cost_std > 1e-9:
            advantages = centered_costs / cost_std
        else:
            advantages = centered_costs

        gradient = (advantages[:, None] * noise).mean(axis=0) / noise_scale
        gradient += l2_anchor * log_multiplier
        log_multiplier = np.clip(
            log_multiplier - learning_rate * gradient,
            log_min,
            log_max,
        )

        history.append(
            TrainingStep(
                iteration=iteration,
                deterministic_true_cost=deterministic.true_total_cost,
                sample_mean_true_cost=float(sample_costs.mean()),
                sample_best_true_cost=float(sample_costs.min()),
                sample_std_true_cost=float(cost_std),
                theta=theta.copy(),
            )
        )

    return TrainingResult(
        theta_names=base_theta.names,
        nominal_theta=base_theta.values,
        initial_theta=initial_theta,
        final_theta=base_theta.values * np.exp(log_multiplier),
        history=tuple(history),
    )
