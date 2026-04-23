"""Train a feature-to-theta model through an additive perturbed GTEP layer."""

from __future__ import annotations

import argparse
import json

import torch

from .dataset import build_synthetic_dataset
from .data import SUPPORTED_CASES
from .probabilistic_layer import investment_cost_vector, solution_scale_vector, solve_oracle
from .torch_layers import AdditivePerturbedGtepLayer, FeatureToTheta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train theta = model(x) through GTEP autograd.")
    parser.add_argument("--case", choices=SUPPORTED_CASES, default="ieee14")
    parser.add_argument("--dataset-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--layer-samples", type=int, default=2)
    parser.add_argument("--epsilon", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--solver", default=None)
    parser.add_argument("--json", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    dataset = build_synthetic_dataset(
        args.case,
        n_samples=args.dataset_size,
        seed=args.seed,
        solver_name=args.solver,
    )
    nominal_theta = investment_cost_vector(dataset.samples[0].data)
    model = FeatureToTheta(
        n_features=len(dataset.feature_names),
        nominal_theta=nominal_theta.values,
    )
    layer = AdditivePerturbedGtepLayer(
        n_samples=args.layer_samples,
        epsilon=args.epsilon,
        seed=args.seed,
        solver_name=args.solver,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    history: list[dict[str, float]] = []
    for epoch in range(args.epochs):
        total_loss = 0.0
        total_regret = 0.0
        for sample in dataset.samples:
            features = torch.as_tensor(sample.features, dtype=torch.float64)
            target = torch.as_tensor(sample.target_solution, dtype=torch.float64)
            scale = torch.as_tensor(solution_scale_vector(sample.data).values, dtype=torch.float64)

            optimizer.zero_grad()
            theta_pred = model(features)
            expected_solution = layer(theta_pred, sample.data)
            loss = torch.mean(((expected_solution - target) / scale) ** 2)
            loss.backward()
            optimizer.step()

            predicted = solve_oracle(
                sample.data,
                theta_pred.detach().cpu().numpy(),
                solver_name=args.solver,
            )
            total_loss += float(loss.detach())
            total_regret += predicted.true_total_cost - sample.target_true_cost

        history.append(
            {
                "epoch": epoch,
                "loss": total_loss / len(dataset.samples),
                "mean_regret": total_regret / len(dataset.samples),
            }
        )

    payload = {
        "case": args.case,
        "dataset_size": args.dataset_size,
        "epochs": args.epochs,
        "layer_samples": args.layer_samples,
        "epsilon": args.epsilon,
        "learning_rate": args.learning_rate,
        "feature_names": dataset.feature_names,
        "theta_names": dataset.theta_names,
        "history": history,
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"Feature-to-theta training through GTEP ({args.case})")
    print(f"  dataset size: {args.dataset_size}")
    print(f"  epochs: {args.epochs}")
    print(f"  layer samples: {args.layer_samples}")
    print(f"  epsilon: {args.epsilon:.4f}")
    print("")
    print("History")
    for row in history:
        print(
            f"  {row['epoch']:03d}: loss={row['loss']:.6f} "
            f"mean_regret={row['mean_regret']:,.2f}"
        )


if __name__ == "__main__":
    main()
