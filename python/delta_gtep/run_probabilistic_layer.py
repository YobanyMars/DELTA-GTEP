"""Run the probabilistic GTEP layer."""

from __future__ import annotations

import argparse
import json

from .data import SUPPORTED_CASES, build_case
from .probabilistic_layer import run_perturbed_layer, solution_vector
from .model import build_model, solve_model, summarize_solution


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a perturbed probabilistic GTEP layer.")
    parser.add_argument(
        "--case",
        choices=SUPPORTED_CASES,
        default="ieee14",
        help="Planning instance to solve. Defaults to ieee14.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=8,
        help="Number of Monte-Carlo oracle calls.",
    )
    parser.add_argument(
        "--noise-scale",
        type=float,
        default=0.20,
        help="Perturbation scale sigma.",
    )
    parser.add_argument(
        "--perturbation",
        choices=("multiplicative", "additive"),
        default="multiplicative",
        help="Perturbation family.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--solver",
        default=None,
        help="Optional Pyomo solver name. Defaults to appsi_highs/highs/cbc/glpk fallback.",
    )
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = build_case(args.case)

    base_model = build_model(data)
    base_result = solve_model(base_model, solver_name=args.solver)
    base_summary = summarize_solution(base_model)
    base_solution = solution_vector(data, base_summary)

    layer_result = run_perturbed_layer(
        data,
        n_samples=args.samples,
        noise_scale=args.noise_scale,
        perturbation=args.perturbation,
        seed=args.seed,
        solver_name=args.solver,
    )

    payload = {
        "case": args.case,
        "perturbation": args.perturbation,
        "samples": args.samples,
        "noise_scale": args.noise_scale,
        "seed": args.seed,
        "base_objective": base_result.objective,
        "base_solution": dict(zip(base_solution.names, base_solution.values.tolist())),
        "theta": dict(zip(layer_result.base_theta.names, layer_result.base_theta.values.tolist())),
        "expected_solution": dict(
            zip(base_solution.names, layer_result.expected_solution.tolist())
        ),
        "mean_true_total_cost": layer_result.mean_true_total_cost,
        "mean_true_investment_cost": layer_result.mean_true_investment_cost,
        "mean_expected_operation_cost": layer_result.mean_expected_operation_cost,
        "sample_true_total_costs": [
            sample.true_total_cost for sample in layer_result.samples
        ],
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"Probabilistic GTEP layer ({args.case})")
    print(f"  perturbation: {args.perturbation}")
    print(f"  samples: {args.samples}")
    print(f"  noise scale: {args.noise_scale:.4f}")
    print(f"  base objective: {base_result.objective:,.2f}")
    print(f"  mean true total cost: {layer_result.mean_true_total_cost:,.2f}")
    print(f"  mean true investment cost: {layer_result.mean_true_investment_cost:,.2f}")
    print(f"  mean expected operation cost: {layer_result.mean_expected_operation_cost:,.2f}")
    print("")
    print("Expected first-stage solution")
    for name, value in zip(base_solution.names, layer_result.expected_solution):
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    main()
