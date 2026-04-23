"""Train surrogate GTEP objective parameters by decision cost."""

from __future__ import annotations

import argparse
import json
from math import isnan

from .data import SUPPORTED_CASES, build_case
from .training import train_surrogate_theta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train GTEP surrogate theta by experience.")
    parser.add_argument(
        "--case",
        choices=SUPPORTED_CASES,
        default="ieee14",
        help="Planning instance to solve. Defaults to ieee14.",
    )
    parser.add_argument("--iterations", type=int, default=8)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--noise-scale", type=float, default=0.25)
    parser.add_argument("--learning-rate", type=float, default=0.12)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--init-noise-scale",
        type=float,
        default=0.0,
        help="Lognormal noise scale for the initial surrogate theta.",
    )
    parser.add_argument("--min-multiplier", type=float, default=0.25)
    parser.add_argument("--max-multiplier", type=float, default=4.0)
    parser.add_argument("--l2-anchor", type=float, default=0.02)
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
    result = train_surrogate_theta(
        data,
        iterations=args.iterations,
        samples_per_iteration=args.samples,
        noise_scale=args.noise_scale,
        learning_rate=args.learning_rate,
        seed=args.seed,
        init_noise_scale=args.init_noise_scale,
        min_multiplier=args.min_multiplier,
        max_multiplier=args.max_multiplier,
        l2_anchor=args.l2_anchor,
        solver_name=args.solver,
    )

    payload = {
        "case": args.case,
        "iterations": args.iterations,
        "samples": args.samples,
        "noise_scale": args.noise_scale,
        "learning_rate": args.learning_rate,
        "init_noise_scale": args.init_noise_scale,
        "seed": args.seed,
        "nominal_theta": dict(zip(result.theta_names, result.nominal_theta.tolist())),
        "initial_theta": dict(zip(result.theta_names, result.initial_theta.tolist())),
        "final_theta": dict(zip(result.theta_names, result.final_theta.tolist())),
        "history": [
            {
                "iteration": step.iteration,
                "deterministic_true_cost": step.deterministic_true_cost,
                "sample_mean_true_cost": step.sample_mean_true_cost,
                "sample_best_true_cost": step.sample_best_true_cost,
                "sample_std_true_cost": step.sample_std_true_cost,
            }
            for step in result.history
        ],
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"Learning by experience ({args.case})")
    print(f"  iterations: {args.iterations}")
    print(f"  samples/iteration: {args.samples}")
    print(f"  noise scale: {args.noise_scale:.4f}")
    print(f"  learning rate: {args.learning_rate:.4f}")
    print(f"  init noise scale: {args.init_noise_scale:.4f}")
    print("")
    print("History")
    for step in result.history:
        if isnan(step.sample_mean_true_cost):
            print(f"  {step.iteration:03d}: deterministic={step.deterministic_true_cost:,.2f}")
            continue
        print(
            f"  {step.iteration:03d}: deterministic={step.deterministic_true_cost:,.2f} "
            f"sample_mean={step.sample_mean_true_cost:,.2f} "
            f"sample_best={step.sample_best_true_cost:,.2f} "
            f"sample_std={step.sample_std_true_cost:,.2f}"
        )
    print("")
    print("Learned theta multipliers vs nominal")
    for name, nominal, initial, final in zip(
        result.theta_names,
        result.nominal_theta,
        result.initial_theta,
        result.final_theta,
    ):
        print(f"  {name}: initial={initial / nominal:.4f} final={final / nominal:.4f}")


if __name__ == "__main__":
    main()
