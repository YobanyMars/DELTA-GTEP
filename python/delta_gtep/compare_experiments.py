"""Compare baseline and decision-focused GTEP learning methods."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .data import SUPPORTED_CASES, build_case
from .dataset import SyntheticSample, build_synthetic_dataset
from .feature_experience import train_feature_experience_es
from .probabilistic_layer import investment_cost_vector, solution_scale_vector, solve_oracle
from .torch_layers import AdditivePerturbedGtepLayer, FeatureToTheta
from .training import train_surrogate_theta


ThetaProvider = Callable[[SyntheticSample], np.ndarray]


@dataclass(frozen=True)
class MethodMetrics:
    name: str
    mean_true_cost: float
    mean_regret: float
    max_regret: float
    mean_decision_mse: float


@dataclass(frozen=True)
class ProbabilisticTrainingResult:
    model: FeatureToTheta
    best_epoch: int
    initial_selection_cost: float
    best_selection_cost: float
    stopped_early: bool


DEFAULT_CONFIG = {
    "case": "ieee14",
    "train_size": 4,
    "validation_size": 1,
    "test_size": 3,
    "seed": 0,
    "seed_count": 1,
    "seed_workers": 0,
    "epochs": 3,
    "regression_epochs": 100,
    "layer_samples": 2,
    "epsilon": 0.08,
    "learning_rate": 0.03,
    "prob_layer_learning_rate": 0.005,
    "prob_layer_patience": 2,
    "prob_layer_min_improvement": 0.01,
    "include_warm_start": False,
    "skip_probabilistic_layer": False,
    "include_autograd_imitation": False,
    "skip_feature_es": True,
    "feature_es_iterations": 3,
    "feature_es_perturbations": 2,
    "feature_es_noise_scale": 0.30,
    "feature_es_learning_rate": 0.08,
    "feature_es_patience": 3,
    "feature_es_init": "regression",
    "include_es": False,
    "es_iterations": 3,
    "es_samples": 4,
    "es_noise_scale": 0.35,
    "es_learning_rate": 0.10,
    "solver": None,
    "json": False,
    "json_out": None,
    "table_out": None,
}


def parse_args() -> argparse.Namespace:
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", type=Path, default=None)
    config_args, remaining_args = config_parser.parse_known_args()

    defaults = dict(DEFAULT_CONFIG)
    if config_args.config is not None:
        defaults.update(_load_config(config_args.config))

    parser = argparse.ArgumentParser(
        description="Run DICE-GTEP method comparisons.",
        parents=[config_parser],
    )
    parser.set_defaults(**defaults)
    parser.add_argument("--case", choices=SUPPORTED_CASES)
    parser.add_argument("--train-size", type=int)
    parser.add_argument("--validation-size", type=int)
    parser.add_argument("--test-size", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seed-count", type=int)
    parser.add_argument("--seed-workers", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--regression-epochs", type=int)
    parser.add_argument("--layer-samples", type=int)
    parser.add_argument("--epsilon", type=float)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--prob-layer-learning-rate", type=float)
    parser.add_argument("--prob-layer-patience", type=int)
    parser.add_argument("--prob-layer-min-improvement", type=float)
    parser.add_argument("--include-warm-start", action=argparse.BooleanOptionalAction)
    parser.add_argument("--skip-probabilistic-layer", action=argparse.BooleanOptionalAction)
    parser.add_argument("--include-autograd-imitation", action=argparse.BooleanOptionalAction)
    parser.add_argument("--skip-feature-es", action=argparse.BooleanOptionalAction)
    parser.add_argument("--feature-es-iterations", type=int)
    parser.add_argument("--feature-es-perturbations", type=int)
    parser.add_argument("--feature-es-noise-scale", type=float)
    parser.add_argument("--feature-es-learning-rate", type=float)
    parser.add_argument("--feature-es-patience", type=int)
    parser.add_argument("--feature-es-init", choices=("mean", "regression"))
    parser.add_argument("--include-es", action=argparse.BooleanOptionalAction)
    parser.add_argument("--es-iterations", type=int)
    parser.add_argument("--es-samples", type=int)
    parser.add_argument("--es-noise-scale", type=float)
    parser.add_argument("--es-learning-rate", type=float)
    parser.add_argument("--solver")
    parser.add_argument("--json", action=argparse.BooleanOptionalAction)
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--table-out", type=Path)
    return parser.parse_args(remaining_args)


def _load_config(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        config = json.load(handle)

    config_values = {
        key: value
        for key, value in config.items()
        if not key.startswith("_")
    }
    unknown_keys = sorted(set(config_values) - set(DEFAULT_CONFIG))
    if unknown_keys:
        joined = ", ".join(unknown_keys)
        raise ValueError(f"Unknown config keys in {path}: {joined}")
    return config_values


def evaluate_policy(
    name: str,
    samples: tuple[SyntheticSample, ...],
    theta_provider: ThetaProvider,
    *,
    solver_name: str | None = None,
) -> MethodMetrics:
    true_costs: list[float] = []
    regrets: list[float] = []
    decision_mses: list[float] = []

    for sample in samples:
        predicted = solve_oracle(sample.data, theta_provider(sample), solver_name=solver_name)
        scale = solution_scale_vector(sample.data).values
        decision_mse = np.mean(((predicted.solution - sample.target_solution) / scale) ** 2)
        regret = predicted.true_total_cost - sample.target_true_cost
        true_costs.append(predicted.true_total_cost)
        regrets.append(regret)
        decision_mses.append(decision_mse)

    return MethodMetrics(
        name=name,
        mean_true_cost=float(np.mean(true_costs)),
        mean_regret=float(np.mean(regrets)),
        max_regret=float(np.max(regrets)),
        mean_decision_mse=float(np.mean(decision_mses)),
    )


def train_probabilistic_layer_model(
    train_samples: tuple[SyntheticSample, ...],
    *,
    validation_samples: tuple[SyntheticSample, ...] = (),
    initial_model: FeatureToTheta | None = None,
    n_features: int,
    epochs: int,
    layer_samples: int,
    epsilon: float,
    learning_rate: float,
    seed: int,
    patience: int = 0,
    min_improvement: float = 0.0,
    solver_name: str | None = None,
) -> ProbabilisticTrainingResult:
    """Train with the paper-style perturbed optimization layer.

    For each sample, the model predicts an investment-cost vector theta. The
    additive perturbed GTEP layer solves oracle(theta + noise), averages the
    first-stage decisions, and exposes an estimated Jacobian for backpropagation.
    The supervised target is the true-theta oracle decision for that sample.
    """

    nominal_theta = np.mean([sample.true_theta for sample in train_samples], axis=0)
    if epochs < 0:
        raise ValueError("epochs must be non-negative")
    if patience < 0:
        raise ValueError("patience must be non-negative")
    if min_improvement < 0:
        raise ValueError("min_improvement must be non-negative")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    model = FeatureToTheta(n_features=n_features, nominal_theta=nominal_theta)
    if initial_model is not None:
        model.load_state_dict(initial_model.state_dict())
    layer = AdditivePerturbedGtepLayer(
        n_samples=layer_samples,
        epsilon=epsilon,
        seed=seed,
        solver_name=solver_name,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    selection_samples = validation_samples if validation_samples else train_samples
    best_state = _clone_state_dict(model)
    best_cost = _evaluate_feature_model_mean_cost(
        model,
        selection_samples,
        solver_name=solver_name,
    )
    initial_cost = best_cost
    best_epoch = 0
    rounds_without_improvement = 0
    stopped_early = False

    for epoch in range(1, epochs + 1):
        for sample in train_samples:
            features = torch.as_tensor(sample.features, dtype=torch.float64)
            target = torch.as_tensor(sample.target_solution, dtype=torch.float64)
            scale = torch.as_tensor(solution_scale_vector(sample.data).values, dtype=torch.float64)

            optimizer.zero_grad()
            theta = model(features)
            expected_solution = layer(theta, sample.data)
            loss = torch.mean(((expected_solution - target) / scale) ** 2)
            loss.backward()
            optimizer.step()

        validation_cost = _evaluate_feature_model_mean_cost(
            model,
            selection_samples,
            solver_name=solver_name,
        )
        improvement_threshold = best_cost * (1.0 - min_improvement)
        if validation_cost < improvement_threshold:
            best_cost = validation_cost
            best_state = _clone_state_dict(model)
            best_epoch = epoch
            rounds_without_improvement = 0
        else:
            rounds_without_improvement += 1
            if patience > 0 and rounds_without_improvement >= patience:
                stopped_early = True
                break

    model.load_state_dict(best_state)
    return ProbabilisticTrainingResult(
        model=model,
        best_epoch=best_epoch,
        initial_selection_cost=initial_cost,
        best_selection_cost=best_cost,
        stopped_early=stopped_early,
    )


def _clone_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def _evaluate_feature_model_mean_cost(
    model: FeatureToTheta,
    samples: tuple[SyntheticSample, ...],
    *,
    solver_name: str | None = None,
) -> float:
    costs: list[float] = []
    with torch.no_grad():
        for sample in samples:
            features = torch.as_tensor(sample.features, dtype=torch.float64)
            theta = model(features).cpu().numpy()
            result = solve_oracle(sample.data, theta, solver_name=solver_name)
            costs.append(result.true_total_cost)
    return float(np.mean(costs))


def train_theta_regression_model(
    train_samples: tuple[SyntheticSample, ...],
    *,
    n_features: int,
    epochs: int,
    learning_rate: float,
) -> FeatureToTheta:
    nominal_theta = np.mean([sample.true_theta for sample in train_samples], axis=0)
    model = FeatureToTheta(n_features=n_features, nominal_theta=nominal_theta)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    for _ in range(epochs):
        for sample in train_samples:
            features = torch.as_tensor(sample.features, dtype=torch.float64)
            target_theta = torch.as_tensor(sample.true_theta, dtype=torch.float64)

            optimizer.zero_grad()
            theta = model(features)
            loss = torch.mean((torch.log(theta / target_theta)) ** 2)
            loss.backward()
            optimizer.step()

    return model


def _validate_args(args: argparse.Namespace) -> None:
    if args.seed_count <= 0:
        raise ValueError("seed_count must be positive")
    if args.seed_workers < 0:
        raise ValueError("seed_workers must be non-negative")
    if args.train_size <= 0:
        raise ValueError("train_size must be positive")
    if args.validation_size < 0:
        raise ValueError("validation_size must be non-negative")
    if args.test_size <= 0:
        raise ValueError("test_size must be positive")
    if args.prob_layer_patience < 0:
        raise ValueError("prob_layer_patience must be non-negative")
    if args.prob_layer_min_improvement < 0:
        raise ValueError("prob_layer_min_improvement must be non-negative")
    if args.prob_layer_learning_rate <= 0:
        raise ValueError("prob_layer_learning_rate must be positive")


def run_comparison(args: argparse.Namespace) -> dict[str, object]:
    _validate_args(args)
    if args.seed_count == 1:
        return _run_single_comparison(args)

    return _run_multi_seed_parallel(args)


def _run_multi_seed_parallel(
    args: argparse.Namespace,
    *,
    print_each: bool = False,
) -> dict[str, object]:
    runs: list[dict[str, object]] = []
    worker_count = _seed_worker_count(args)
    seed_args_list = []
    for offset in range(args.seed_count):
        seed_args = argparse.Namespace(**vars(args))
        seed_args.seed = args.seed + offset
        seed_args_list.append(seed_args)

    with ProcessPoolExecutor(max_workers=worker_count) as executor:
        future_to_seed = {
            executor.submit(_run_single_comparison, seed_args): seed_args.seed
            for seed_args in seed_args_list
        }
        for future in as_completed(future_to_seed):
            run = future.result()
            runs.append(run)
            if print_each:
                _print_single_seed_payload(run, title=f"Seed {run['seed']} result")
                print("", flush=True)

    runs.sort(key=lambda run: run["seed"])
    return _aggregate_runs(args, runs, worker_count=worker_count)


def _seed_worker_count(args: argparse.Namespace) -> int:
    if args.seed_count <= 1:
        return 1
    if args.seed_workers > 0:
        return min(args.seed_count, args.seed_workers)
    cpu_count = os.cpu_count() or 2
    return min(args.seed_count, max(1, cpu_count - 2))


def _run_single_comparison(args: argparse.Namespace) -> dict[str, object]:
    if getattr(args, "seed_count", 1) > 1:
        torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    dataset = build_synthetic_dataset(
        args.case,
        n_samples=args.train_size + args.validation_size + args.test_size,
        seed=args.seed,
        solver_name=args.solver,
    )
    train_samples = dataset.samples[: args.train_size]
    validation_start = args.train_size
    validation_end = validation_start + args.validation_size
    validation_samples = dataset.samples[validation_start:validation_end]
    test_samples = dataset.samples[validation_end:]

    base_theta = investment_cost_vector(build_case(args.case)).values
    mean_train_theta = np.mean([sample.true_theta for sample in train_samples], axis=0)

    regression_model = train_theta_regression_model(
        train_samples,
        n_features=len(dataset.feature_names),
        epochs=args.regression_epochs,
        learning_rate=args.learning_rate,
    )
    probabilistic_model = None
    probabilistic_result = None
    if not args.skip_probabilistic_layer:
        probabilistic_result = train_probabilistic_layer_model(
            train_samples,
            validation_samples=validation_samples,
            initial_model=regression_model,
            n_features=len(dataset.feature_names),
            epochs=args.epochs,
            layer_samples=args.layer_samples,
            epsilon=args.epsilon,
            learning_rate=args.prob_layer_learning_rate,
            seed=args.seed,
            patience=args.prob_layer_patience,
            min_improvement=args.prob_layer_min_improvement,
            solver_name=args.solver,
        )
        probabilistic_model = probabilistic_result.model
    feature_model = None
    if args.include_autograd_imitation:
        feature_result = train_probabilistic_layer_model(
            train_samples,
            validation_samples=validation_samples,
            initial_model=regression_model,
            n_features=len(dataset.feature_names),
            epochs=args.epochs,
            layer_samples=args.layer_samples,
            epsilon=args.epsilon,
            learning_rate=args.prob_layer_learning_rate,
            seed=args.seed,
            patience=args.prob_layer_patience,
            min_improvement=args.prob_layer_min_improvement,
            solver_name=args.solver,
        )
        feature_model = feature_result.model
    feature_es_result = None
    if not args.skip_feature_es:
        initial_weights = None
        if args.feature_es_init == "regression":
            initial_weights = regression_model.linear.weight.detach().cpu().numpy().T.copy()
        elif args.feature_es_init != "mean":
            raise ValueError("feature_es_init must be 'mean' or 'regression'")

        feature_es_result = train_feature_experience_es(
            train_samples,
            validation_samples=validation_samples,
            initial_weights=initial_weights,
            iterations=args.feature_es_iterations,
            perturbations=args.feature_es_perturbations,
            noise_scale=args.feature_es_noise_scale,
            learning_rate=args.feature_es_learning_rate,
            seed=args.seed,
            patience=args.feature_es_patience,
            solver_name=args.solver,
        )

    def probabilistic_theta(sample: SyntheticSample) -> np.ndarray:
        if probabilistic_model is None:
            raise RuntimeError("feature_probabilistic_layer was not trained")
        with torch.no_grad():
            features = torch.as_tensor(sample.features, dtype=torch.float64)
            return probabilistic_model(features).cpu().numpy()

    def warm_start_theta(sample: SyntheticSample) -> np.ndarray:
        with torch.no_grad():
            features = torch.as_tensor(sample.features, dtype=torch.float64)
            return regression_model(features).cpu().numpy()

    def feature_theta(sample: SyntheticSample) -> np.ndarray:
        if feature_model is None:
            raise RuntimeError("feature_autograd_imitation was not trained")
        with torch.no_grad():
            features = torch.as_tensor(sample.features, dtype=torch.float64)
            return feature_model(features).cpu().numpy()

    def feature_experience_theta(sample: SyntheticSample) -> np.ndarray:
        if feature_es_result is None:
            raise RuntimeError("feature_experience_es was not trained")
        return feature_es_result.model.predict(sample.features)

    metrics = [
        evaluate_policy(
            "oracle_true_theta",
            test_samples,
            lambda sample: sample.true_theta,
            solver_name=args.solver,
        ),
        evaluate_policy(
            "nominal_theta",
            test_samples,
            lambda sample: base_theta,
            solver_name=args.solver,
        ),
        evaluate_policy(
            "train_mean_theta",
            test_samples,
            lambda sample: mean_train_theta,
            solver_name=args.solver,
        ),
    ]

    if probabilistic_model is not None:
        if args.include_warm_start:
            metrics.append(
                evaluate_policy(
                    "prob_layer_warm_start",
                    test_samples,
                    warm_start_theta,
                    solver_name=args.solver,
                )
            )
        metrics.append(
            evaluate_policy(
                "feature_probabilistic_layer",
                test_samples,
                probabilistic_theta,
                solver_name=args.solver,
            )
        )

    if feature_model is not None:
        metrics.append(
            evaluate_policy(
                "feature_autograd_imitation",
                test_samples,
                feature_theta,
                solver_name=args.solver,
            )
        )

    if feature_es_result is not None:
        metrics.append(
            evaluate_policy(
                "feature_experience_es",
                test_samples,
                feature_experience_theta,
                solver_name=args.solver,
            )
        )

    if args.include_es:
        es_cache: dict[int, np.ndarray] = {}

        def es_theta(sample: SyntheticSample) -> np.ndarray:
            key = id(sample)
            if key not in es_cache:
                result = train_surrogate_theta(
                    sample.data,
                    iterations=args.es_iterations,
                    samples_per_iteration=args.es_samples,
                    noise_scale=args.es_noise_scale,
                    learning_rate=args.es_learning_rate,
                    seed=args.seed,
                    init_noise_scale=0.8,
                    solver_name=args.solver,
                )
                es_cache[key] = result.final_theta
            return es_cache[key]

        metrics.append(
            evaluate_policy(
                "per_sample_experience_es",
                test_samples,
                es_theta,
                solver_name=args.solver,
            )
        )

    return {
        "case": args.case,
        "train_size": args.train_size,
        "validation_size": args.validation_size,
        "test_size": args.test_size,
        "seed": args.seed,
        "seed_count": 1,
        "epochs": args.epochs,
        "regression_epochs": args.regression_epochs,
        "prob_layer_learning_rate": args.prob_layer_learning_rate,
        "prob_layer_patience": args.prob_layer_patience,
        "prob_layer_min_improvement": args.prob_layer_min_improvement,
        "include_warm_start": args.include_warm_start,
        "skip_probabilistic_layer": args.skip_probabilistic_layer,
        "prob_layer_best_epoch": (
            probabilistic_result.best_epoch if probabilistic_result is not None else None
        ),
        "prob_layer_initial_selection_cost": (
            probabilistic_result.initial_selection_cost
            if probabilistic_result is not None
            else None
        ),
        "prob_layer_best_selection_cost": (
            probabilistic_result.best_selection_cost if probabilistic_result is not None else None
        ),
        "prob_layer_stopped_early": (
            probabilistic_result.stopped_early if probabilistic_result is not None else None
        ),
        "include_autograd_imitation": args.include_autograd_imitation,
        "feature_es_iterations": args.feature_es_iterations,
        "feature_es_perturbations": args.feature_es_perturbations,
        "feature_es_patience": args.feature_es_patience,
        "feature_es_init": args.feature_es_init,
        "feature_es_history": (
            [
                {
                    "iteration": step.iteration,
                    "train_mean_true_cost": step.train_mean_true_cost,
                    "train_mean_regret": step.train_mean_regret,
                    "validation_mean_true_cost": step.validation_mean_true_cost,
                    "validation_mean_regret": step.validation_mean_regret,
                    "is_best": step.is_best,
                    "perturbation_mean_cost": _finite_or_none(step.perturbation_mean_cost),
                    "perturbation_best_cost": _finite_or_none(step.perturbation_best_cost),
                    "perturbation_std_cost": _finite_or_none(step.perturbation_std_cost),
                }
                for step in feature_es_result.history
            ]
            if feature_es_result is not None
            else []
        ),
        "feature_es_best_iteration": (
            feature_es_result.best_iteration if feature_es_result is not None else None
        ),
        "feature_es_best_validation_mean_true_cost": (
            feature_es_result.best_validation_mean_true_cost
            if feature_es_result is not None
            else None
        ),
        "feature_es_best_validation_mean_regret": (
            feature_es_result.best_validation_mean_regret
            if feature_es_result is not None
            else None
        ),
        "feature_es_stopped_early": (
            feature_es_result.stopped_early if feature_es_result is not None else None
        ),
        "feature_es_stop_iteration": (
            feature_es_result.stop_iteration if feature_es_result is not None else None
        ),
        "feature_names": dataset.feature_names,
        "theta_names": dataset.theta_names,
        "methods": [
            {
                "name": metric.name,
                "mean_true_cost": metric.mean_true_cost,
                "mean_regret": metric.mean_regret,
                "max_regret": metric.max_regret,
                "mean_decision_mse": metric.mean_decision_mse,
            }
            for metric in metrics
        ],
    }


def _aggregate_runs(
    args: argparse.Namespace,
    runs: list[dict[str, object]],
    *,
    worker_count: int = 1,
) -> dict[str, object]:
    method_order = [row["name"] for row in runs[0]["methods"]]
    aggregate_methods = []
    metric_keys = (
        "mean_true_cost",
        "mean_regret",
        "max_regret",
        "mean_decision_mse",
    )

    for method_name in method_order:
        rows = [
            next(row for row in run["methods"] if row["name"] == method_name)
            for run in runs
        ]
        aggregate_row = {"name": method_name}
        for key in metric_keys:
            values = np.array([row[key] for row in rows], dtype=float)
            aggregate_row[f"{key}_mean"] = float(np.mean(values))
            aggregate_row[f"{key}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        aggregate_methods.append(aggregate_row)

    return {
        "case": args.case,
        "train_size": args.train_size,
        "validation_size": args.validation_size,
        "test_size": args.test_size,
        "seed_start": args.seed,
        "seed_count": args.seed_count,
        "seed_workers": worker_count,
        "seeds": [run["seed"] for run in runs],
        "epochs": args.epochs,
        "regression_epochs": args.regression_epochs,
        "prob_layer_learning_rate": args.prob_layer_learning_rate,
        "prob_layer_patience": args.prob_layer_patience,
        "prob_layer_min_improvement": args.prob_layer_min_improvement,
        "include_warm_start": args.include_warm_start,
        "skip_probabilistic_layer": args.skip_probabilistic_layer,
        "include_autograd_imitation": args.include_autograd_imitation,
        "feature_es_iterations": args.feature_es_iterations,
        "feature_es_perturbations": args.feature_es_perturbations,
        "feature_es_patience": args.feature_es_patience,
        "feature_es_init": args.feature_es_init,
        "runs": runs,
        "aggregate_methods": aggregate_methods,
    }


def _finite_or_none(value: float) -> float | None:
    if isfinite(value):
        return value
    return None


def _write_json_payload(payload: dict[str, object], path: Path | str | None) -> None:
    if path is None:
        return
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _write_text_report(report: str, path: Path | str | None) -> None:
    if path is None:
        return
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.seed_count > 1 and not args.json:
        _validate_args(args)
        worker_count = _seed_worker_count(args)
        header = _render_multi_seed_header(
            case=args.case,
            train_size=args.train_size,
            validation_size=args.validation_size,
            test_size=args.test_size,
            seed_start=args.seed,
            seed_count=args.seed_count,
            seed_workers=worker_count,
        )
        print(header, end="")
        payload = _run_multi_seed_parallel(args, print_each=True)
        _write_json_payload(payload, args.json_out)
        aggregate_text = _render_aggregate_payload(payload)
        print(aggregate_text, end="")
        _write_text_report(_render_multi_seed_payload(payload), args.table_out)
        return

    payload = run_comparison(args)
    _write_json_payload(payload, args.json_out)

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        _write_text_report(_render_payload_text(payload), args.table_out)
        return

    if payload["seed_count"] > 1:
        report = _render_payload_text(payload)
        print(report, end="")
        _write_text_report(report, args.table_out)
        return

    report = _render_payload_text(payload)
    print(report, end="")
    _write_text_report(report, args.table_out)


def _print_single_seed_payload(payload: dict[str, object], *, title: str | None = None) -> None:
    print(_render_single_seed_payload(payload, title=title), end="")


def _print_multi_seed_payload(payload: dict[str, object]) -> None:
    print(_render_multi_seed_payload(payload), end="")


def _print_aggregate_payload(payload: dict[str, object]) -> None:
    print(_render_aggregate_payload(payload), end="")


def _render_single_seed_payload(payload: dict[str, object], *, title: str | None = None) -> str:
    if title is None:
        title = f"DICE-GTEP experiment comparison ({payload['case']})"
    lines = [
        title,
        (
            f"  train/validation/test: "
            f"{payload['train_size']}/{payload['validation_size']}/{payload['test_size']}"
        ),
        f"  seed: {payload['seed']}",
        "",
        (
            f"{'method':<28} {'mean_cost':>14} {'mean_regret':>14} "
            f"{'max_regret':>14} {'decision_mse':>14}"
        ),
        "-" * 88,
    ]
    for row in payload["methods"]:
        lines.append(
            f"{row['name']:<28} "
            f"{row['mean_true_cost']:>14,.2f} "
            f"{row['mean_regret']:>14,.2f} "
            f"{row['max_regret']:>14,.2f} "
            f"{row['mean_decision_mse']:>14.6f}"
        )
    return "\n".join(lines) + "\n"


def _render_multi_seed_header(
    *,
    case: str,
    train_size: int,
    validation_size: int,
    test_size: int,
    seed_start: int,
    seed_count: int,
    seed_workers: int,
) -> str:
    return (
        f"DICE-GTEP experiment comparison ({case})\n"
        f"  train/validation/test: {train_size}/{validation_size}/{test_size}\n"
        f"  seeds: {seed_start}..{seed_start + seed_count - 1}\n"
        f"  seed workers: {seed_workers}\n\n"
    )


def _render_aggregate_payload(payload: dict[str, object]) -> str:
    lines = [
        "Aggregate over seeds",
        (
            f"{'method':<28} {'cost_mean':>12} {'cost_std':>12} "
            f"{'regret_mean':>12} {'regret_std':>12} "
            f"{'max_regret':>12} {'mse_mean':>12}"
        ),
        "-" * 108,
    ]
    for row in payload["aggregate_methods"]:
        lines.append(
            f"{row['name']:<28} "
            f"{row['mean_true_cost_mean']:>12,.2f} "
            f"{row['mean_true_cost_std']:>12,.2f} "
            f"{row['mean_regret_mean']:>12,.2f} "
            f"{row['mean_regret_std']:>12,.2f} "
            f"{row['max_regret_mean']:>12,.2f} "
            f"{row['mean_decision_mse_mean']:>12.6f}"
        )
    return "\n".join(lines) + "\n"


def _render_multi_seed_payload(payload: dict[str, object]) -> str:
    parts = [
        _render_multi_seed_header(
            case=payload["case"],
            train_size=payload["train_size"],
            validation_size=payload["validation_size"],
            test_size=payload["test_size"],
            seed_start=payload["seed_start"],
            seed_count=payload["seed_count"],
            seed_workers=payload["seed_workers"],
        )
    ]
    for run in payload["runs"]:
        parts.append(_render_single_seed_payload(run, title=f"Seed {run['seed']} result"))
        parts.append("\n")
    parts.append(_render_aggregate_payload(payload))
    return "".join(parts)


def _render_payload_text(payload: dict[str, object]) -> str:
    if payload["seed_count"] > 1:
        return _render_multi_seed_payload(payload)
    return _render_single_seed_payload(payload)


if __name__ == "__main__":
    main()
