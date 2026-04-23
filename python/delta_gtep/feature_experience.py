"""Shared feature model trained by true decision cost."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dataset import SyntheticSample
from .probabilistic_layer import solve_oracle


@dataclass(frozen=True)
class FeatureExperienceStep:
    iteration: int
    train_mean_true_cost: float
    train_mean_regret: float
    validation_mean_true_cost: float
    validation_mean_regret: float
    is_best: bool
    perturbation_mean_cost: float
    perturbation_best_cost: float
    perturbation_std_cost: float


@dataclass(frozen=True)
class FeatureExperienceModel:
    nominal_theta: np.ndarray
    weights: np.ndarray
    min_log_multiplier: float
    max_log_multiplier: float

    def predict(self, features: np.ndarray) -> np.ndarray:
        log_multiplier = np.clip(
            np.asarray(features, dtype=float) @ self.weights,
            self.min_log_multiplier,
            self.max_log_multiplier,
        )
        return self.nominal_theta * np.exp(log_multiplier)


@dataclass(frozen=True)
class FeatureExperienceResult:
    model: FeatureExperienceModel
    history: tuple[FeatureExperienceStep, ...]
    best_iteration: int
    best_validation_mean_true_cost: float
    best_validation_mean_regret: float
    stopped_early: bool
    stop_iteration: int


def train_feature_experience_es(
    train_samples: tuple[SyntheticSample, ...],
    *,
    validation_samples: tuple[SyntheticSample, ...] = (),
    initial_weights: np.ndarray | None = None,
    iterations: int,
    perturbations: int,
    noise_scale: float,
    learning_rate: float,
    seed: int = 0,
    patience: int = 0,
    min_multiplier: float = 0.25,
    max_multiplier: float = 4.0,
    l2_anchor: float = 0.02,
    solver_name: str | None = None,
) -> FeatureExperienceResult:
    """Train a shared ``theta = model(x)`` policy with true-cost ES updates."""

    if not train_samples:
        raise ValueError("train_samples must not be empty")
    if validation_samples is None:
        validation_samples = ()
    if iterations <= 0:
        raise ValueError("iterations must be positive")
    if perturbations <= 0:
        raise ValueError("perturbations must be positive")
    if noise_scale <= 0:
        raise ValueError("noise_scale must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if patience < 0:
        raise ValueError("patience must be non-negative")

    rng = np.random.default_rng(seed)
    nominal_theta = np.mean([sample.true_theta for sample in train_samples], axis=0)
    n_features = train_samples[0].features.size
    n_theta = nominal_theta.size
    if initial_weights is None:
        weights = np.zeros((n_features, n_theta), dtype=float)
    else:
        weights = np.asarray(initial_weights, dtype=float).copy()
        if weights.shape != (n_features, n_theta):
            raise ValueError(
                "initial_weights must have shape "
                f"{(n_features, n_theta)}, got {weights.shape}"
            )
    anchor_weights = weights.copy()
    log_min = float(np.log(min_multiplier))
    log_max = float(np.log(max_multiplier))
    history: list[FeatureExperienceStep] = []
    selection_samples = validation_samples if validation_samples else train_samples
    best_weights = weights.copy()
    best_iteration = 0
    best_selection_cost = float("inf")
    best_selection_regret = float("inf")
    rounds_without_improvement = 0
    stopped_early = False
    stop_iteration = iterations

    for iteration in range(iterations + 1):
        model = FeatureExperienceModel(
            nominal_theta=nominal_theta,
            weights=weights.copy(),
            min_log_multiplier=log_min,
            max_log_multiplier=log_max,
        )
        train_cost, train_regret = _evaluate_mean_cost_and_regret(
            train_samples,
            model,
            solver_name=solver_name,
        )
        validation_cost, validation_regret = _evaluate_mean_cost_and_regret(
            selection_samples,
            model,
            solver_name=solver_name,
        )
        is_best = validation_cost < best_selection_cost
        if is_best:
            best_weights = weights.copy()
            best_iteration = iteration
            best_selection_cost = validation_cost
            best_selection_regret = validation_regret
            rounds_without_improvement = 0
        else:
            rounds_without_improvement += 1

        should_stop = patience > 0 and rounds_without_improvement >= patience
        if iteration == iterations or should_stop:
            stopped_early = should_stop
            stop_iteration = iteration
            history.append(
                FeatureExperienceStep(
                    iteration=iteration,
                    train_mean_true_cost=train_cost,
                    train_mean_regret=train_regret,
                    validation_mean_true_cost=validation_cost,
                    validation_mean_regret=validation_regret,
                    is_best=is_best,
                    perturbation_mean_cost=float("nan"),
                    perturbation_best_cost=float("nan"),
                    perturbation_std_cost=float("nan"),
                )
            )
            break

        losses: list[float] = []
        signed_noises: list[np.ndarray] = []
        for _ in range(perturbations):
            noise = rng.normal(size=weights.shape)
            for sign in (1.0, -1.0):
                perturbed_model = FeatureExperienceModel(
                    nominal_theta=nominal_theta,
                    weights=weights + sign * noise_scale * noise,
                    min_log_multiplier=log_min,
                    max_log_multiplier=log_max,
                )
                cost, _ = _evaluate_mean_cost_and_regret(
                    train_samples,
                    perturbed_model,
                    solver_name=solver_name,
                )
                losses.append(cost)
                signed_noises.append(sign * noise)

        losses_array = np.array(losses, dtype=float)
        centered = losses_array - losses_array.mean()
        std = losses_array.std()
        if std > 1e-9:
            advantages = centered / std
        else:
            advantages = centered

        gradient = np.zeros_like(weights)
        for advantage, signed_noise in zip(advantages, signed_noises):
            gradient += advantage * signed_noise
        gradient /= len(signed_noises) * noise_scale
        gradient += l2_anchor * (weights - anchor_weights)
        weights -= learning_rate * gradient

        history.append(
            FeatureExperienceStep(
                iteration=iteration,
                train_mean_true_cost=train_cost,
                train_mean_regret=train_regret,
                validation_mean_true_cost=validation_cost,
                validation_mean_regret=validation_regret,
                is_best=is_best,
                perturbation_mean_cost=float(losses_array.mean()),
                perturbation_best_cost=float(losses_array.min()),
                perturbation_std_cost=float(std),
            )
        )

    return FeatureExperienceResult(
        model=FeatureExperienceModel(
            nominal_theta=nominal_theta,
            weights=best_weights,
            min_log_multiplier=log_min,
            max_log_multiplier=log_max,
        ),
        history=tuple(history),
        best_iteration=best_iteration,
        best_validation_mean_true_cost=best_selection_cost,
        best_validation_mean_regret=best_selection_regret,
        stopped_early=stopped_early,
        stop_iteration=stop_iteration,
    )


def _evaluate_mean_cost_and_regret(
    samples: tuple[SyntheticSample, ...],
    model: FeatureExperienceModel,
    *,
    solver_name: str | None,
) -> tuple[float, float]:
    costs: list[float] = []
    regrets: list[float] = []
    for sample in samples:
        theta = model.predict(sample.features)
        result = solve_oracle(sample.data, theta, solver_name=solver_name)
        costs.append(result.true_total_cost)
        regrets.append(result.true_total_cost - sample.target_true_cost)
    return float(np.mean(costs)), float(np.mean(regrets))
