"""Probabilistic optimization layer for the GTEP oracle.

This module implements a first, black-box version of the probabilistic CO layer
from Dalle et al. for our GTEP setting. The objective direction theta is the
linear investment-cost vector of candidate assets. The oracle is the Pyomo MILP.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from .data import GtepData
from .model import build_model, solve_model, summarize_solution

PerturbationKind = Literal["multiplicative", "additive"]


@dataclass(frozen=True)
class CostVector:
    names: tuple[str, ...]
    values: np.ndarray


@dataclass(frozen=True)
class OracleSample:
    index: int
    theta: np.ndarray
    solution: np.ndarray
    perturbed_objective: float
    true_investment_cost: float
    expected_operation_cost: float
    true_total_cost: float
    summary: dict[str, object]


@dataclass(frozen=True)
class ProbabilisticLayerResult:
    base_theta: CostVector
    expected_solution: np.ndarray
    mean_true_total_cost: float
    mean_true_investment_cost: float
    mean_expected_operation_cost: float
    samples: tuple[OracleSample, ...]


@dataclass(frozen=True)
class AdditiveJacobianResult:
    base_theta: CostVector
    expected_solution: np.ndarray
    jacobian: np.ndarray


def investment_cost_vector(data: GtepData) -> CostVector:
    """Return the linear investment-cost vector theta for candidate assets."""

    names: list[str] = []
    values: list[float] = []

    for gen in data.candidate_generators:
        names.extend((f"gen:{gen.name}:fixed", f"gen:{gen.name}:capacity"))
        values.extend((gen.fixed_cost, gen.capacity_cost))

    for line in data.candidate_lines:
        names.extend((f"line:{line.name}:fixed", f"line:{line.name}:capacity"))
        values.extend((line.fixed_cost, line.capacity_cost))

    return CostVector(names=tuple(names), values=np.array(values, dtype=float))


def solution_vector(data: GtepData, summary: dict[str, object]) -> CostVector:
    """Return the first-stage decision vector paired with investment costs."""

    names: list[str] = []
    values: list[float] = []
    candidate_generators = summary["candidate_generators"]
    candidate_lines = summary["candidate_lines"]

    for gen in data.candidate_generators:
        values_for_gen = candidate_generators[gen.name]
        names.extend((f"gen:{gen.name}:build", f"gen:{gen.name}:capacity"))
        values.extend((values_for_gen["build"], values_for_gen["capacity"]))

    for line in data.candidate_lines:
        values_for_line = candidate_lines[line.name]
        names.extend((f"line:{line.name}:build", f"line:{line.name}:capacity"))
        values.extend((values_for_line["build"], values_for_line["capacity"]))

    return CostVector(names=tuple(names), values=np.array(values, dtype=float))


def solution_scale_vector(data: GtepData) -> CostVector:
    """Return natural scales for first-stage solution components."""

    names: list[str] = []
    values: list[float] = []

    for gen in data.candidate_generators:
        names.extend((f"gen:{gen.name}:build", f"gen:{gen.name}:capacity"))
        values.extend((1.0, max(gen.capacity, 1.0)))

    for line in data.candidate_lines:
        names.extend((f"line:{line.name}:build", f"line:{line.name}:capacity"))
        values.extend((1.0, max(line.capacity, 1.0)))

    return CostVector(names=tuple(names), values=np.array(values, dtype=float))


def with_investment_cost_vector(data: GtepData, theta: np.ndarray) -> GtepData:
    """Return a copy of data whose candidate investment costs are set to theta."""

    expected_size = 2 * (len(data.candidate_generators) + len(data.candidate_lines))
    if theta.shape != (expected_size,):
        raise ValueError(f"Expected theta shape {(expected_size,)}, got {theta.shape}")

    index = 0
    candidate_generators = []
    for gen in data.candidate_generators:
        fixed_cost = float(theta[index])
        capacity_cost = float(theta[index + 1])
        candidate_generators.append(
            replace(gen, fixed_cost=fixed_cost, capacity_cost=capacity_cost)
        )
        index += 2

    candidate_lines = []
    for line in data.candidate_lines:
        fixed_cost = float(theta[index])
        capacity_cost = float(theta[index + 1])
        candidate_lines.append(
            replace(line, fixed_cost=fixed_cost, capacity_cost=capacity_cost)
        )
        index += 2

    return replace(
        data,
        candidate_generators=tuple(candidate_generators),
        candidate_lines=tuple(candidate_lines),
    )


def solve_oracle(data: GtepData, theta: np.ndarray, solver_name: str | None = None) -> OracleSample:
    """Solve the GTEP oracle for one investment-cost vector."""

    perturbed_data = with_investment_cost_vector(data, theta)
    model = build_model(perturbed_data)
    result = solve_model(model, solver_name=solver_name)
    summary = summarize_solution(model)
    y = solution_vector(data, summary).values
    true_investment_cost = float(investment_cost_vector(data).values @ y)
    expected_operation_cost = result.expected_operation_cost

    return OracleSample(
        index=0,
        theta=theta,
        solution=y,
        perturbed_objective=result.objective,
        true_investment_cost=true_investment_cost,
        expected_operation_cost=expected_operation_cost,
        true_total_cost=true_investment_cost + expected_operation_cost,
        summary=summary,
    )


def run_perturbed_layer(
    data: GtepData,
    *,
    n_samples: int,
    noise_scale: float,
    perturbation: PerturbationKind = "multiplicative",
    theta: np.ndarray | None = None,
    seed: int = 0,
    solver_name: str | None = None,
) -> ProbabilisticLayerResult:
    """Run a Monte-Carlo probabilistic GTEP layer.

    Multiplicative perturbations preserve positive investment-cost signs:
    ``theta_tilde = theta * exp(sigma * z - sigma^2 / 2)``.
    """

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if noise_scale < 0:
        raise ValueError("noise_scale must be non-negative")

    data_theta = investment_cost_vector(data)
    theta_values = data_theta.values if theta is None else np.array(theta, dtype=float)
    if theta_values.shape != data_theta.values.shape:
        raise ValueError(f"Expected theta shape {data_theta.values.shape}, got {theta_values.shape}")
    base_theta = CostVector(names=data_theta.names, values=theta_values)
    rng = np.random.default_rng(seed)
    samples: list[OracleSample] = []

    for index in range(n_samples):
        noise = rng.normal(size=base_theta.values.shape)
        theta = _perturb_theta(
            base_theta.values,
            noise,
            noise_scale=noise_scale,
            perturbation=perturbation,
        )
        sample = solve_oracle(data, theta, solver_name=solver_name)
        samples.append(replace(sample, index=index))

    solution_matrix = np.stack([sample.solution for sample in samples], axis=0)

    return ProbabilisticLayerResult(
        base_theta=base_theta,
        expected_solution=solution_matrix.mean(axis=0),
        mean_true_total_cost=float(np.mean([sample.true_total_cost for sample in samples])),
        mean_true_investment_cost=float(np.mean([sample.true_investment_cost for sample in samples])),
        mean_expected_operation_cost=float(
            np.mean([sample.expected_operation_cost for sample in samples])
        ),
        samples=tuple(samples),
    )


def estimate_additive_jacobian(
    data: GtepData,
    theta: np.ndarray,
    *,
    n_samples: int,
    epsilon: float,
    relative_scale: bool = True,
    seed: int = 0,
    solver_name: str | None = None,
) -> AdditiveJacobianResult:
    """Estimate the Jacobian of E[f(theta + epsilon Z)].

    The estimator uses antithetic finite differences:

    J ~= E[(f(theta + eps*s*z) - f(theta - eps*s*z)) z^T / (2 eps s)]

    where ``s = max(abs(theta), 1)`` if relative scaling is enabled. This is the
    practical additive-perturbation counterpart used by the PyTorch autograd
    wrapper.
    """

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")
    if epsilon <= 0:
        raise ValueError("epsilon must be positive")

    data_theta = investment_cost_vector(data)
    theta_values = np.array(theta, dtype=float)
    if theta_values.shape != data_theta.values.shape:
        raise ValueError(f"Expected theta shape {data_theta.values.shape}, got {theta_values.shape}")

    rng = np.random.default_rng(seed)
    scale = np.maximum(np.abs(theta_values), 1.0) if relative_scale else np.ones_like(theta_values)
    expected_solution = np.zeros(theta_values.shape, dtype=float)
    jacobian = np.zeros((theta_values.size, theta_values.size), dtype=float)

    for _ in range(n_samples):
        noise = rng.normal(size=theta_values.shape)
        theta_plus = theta_values + epsilon * scale * noise
        theta_minus = theta_values - epsilon * scale * noise
        y_plus = solve_oracle(data, theta_plus, solver_name=solver_name).solution
        y_minus = solve_oracle(data, theta_minus, solver_name=solver_name).solution
        expected_solution += 0.5 * (y_plus + y_minus)
        jacobian += np.outer(y_plus - y_minus, noise / (2.0 * epsilon * scale))

    expected_solution /= n_samples
    jacobian /= n_samples

    return AdditiveJacobianResult(
        base_theta=CostVector(names=data_theta.names, values=theta_values),
        expected_solution=expected_solution,
        jacobian=jacobian,
    )


def _perturb_theta(
    theta: np.ndarray,
    noise: np.ndarray,
    *,
    noise_scale: float,
    perturbation: PerturbationKind,
) -> np.ndarray:
    if perturbation == "multiplicative":
        return theta * np.exp(noise_scale * noise - 0.5 * noise_scale**2)
    if perturbation == "additive":
        return np.maximum(theta + noise_scale * noise, 1e-6)
    raise ValueError(f"Unknown perturbation kind: {perturbation}")
