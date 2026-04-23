"""Run the baseline GTEP optimization."""

from __future__ import annotations

import argparse
import json

from .data import SUPPORTED_CASES, build_case
from .model import build_model, solve_model, summarize_solution


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Solve a baseline GTEP model.")
    parser.add_argument(
        "--case",
        choices=SUPPORTED_CASES,
        default="ieee14",
        help="Planning instance to solve. Defaults to ieee14.",
    )
    parser.add_argument(
        "--solver",
        default=None,
        help="Optional Pyomo solver name. Defaults to appsi_highs/highs/cbc/glpk fallback.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print machine-readable JSON instead of a text summary.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = build_case(args.case)
    model = build_model(data)
    result = solve_model(model, solver_name=args.solver)
    summary = summarize_solution(model)

    payload = {
        "case": args.case,
        "status": result.status,
        "termination": result.termination,
        "objective": result.objective,
        "investment_cost": result.investment_cost,
        "expected_operation_cost": result.expected_operation_cost,
        "n_buses": len(data.buses),
        "n_existing_lines": len(data.existing_lines),
        "n_candidate_lines": len(data.candidate_lines),
        "n_existing_generators": len(data.existing_generators),
        "n_candidate_generators": len(data.candidate_generators),
        "solution": summary,
    }

    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
        return

    print(f"Baseline GTEP solve ({args.case})")
    print(f"  status: {result.status}")
    print(f"  termination: {result.termination}")
    print(f"  buses: {len(data.buses)}")
    print(f"  existing lines: {len(data.existing_lines)}")
    print(f"  candidate lines: {len(data.candidate_lines)}")
    print(f"  existing generators: {len(data.existing_generators)}")
    print(f"  candidate generators: {len(data.candidate_generators)}")
    print(f"  objective: {result.objective:,.2f}")
    print(f"  investment cost: {result.investment_cost:,.2f}")
    print(f"  expected operation cost: {result.expected_operation_cost:,.2f}")
    print("")
    print("Candidate generators")
    for name, values in summary["candidate_generators"].items():
        print(f"  {name}: build={values['build']} capacity={values['capacity']:.2f}")
    print("")
    print("Candidate lines")
    for name, values in summary["candidate_lines"].items():
        print(f"  {name}: build={values['build']} capacity={values['capacity']:.2f}")
    print("")
    print("Load shedding")
    for scenario_name, shed in summary["shed_by_scenario"].items():
        print(f"  {scenario_name}: {shed:.4f}")


if __name__ == "__main__":
    main()
