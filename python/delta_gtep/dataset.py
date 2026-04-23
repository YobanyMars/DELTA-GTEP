"""Synthetic feature-conditioned GTEP dataset."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .data import GtepData, Scenario, build_case
from .probabilistic_layer import investment_cost_vector, solve_oracle


@dataclass(frozen=True)
class SyntheticSample:
    features: np.ndarray
    data: GtepData
    true_theta: np.ndarray
    target_solution: np.ndarray
    target_true_cost: float


@dataclass(frozen=True)
class SyntheticDataset:
    feature_names: tuple[str, ...]
    theta_names: tuple[str, ...]
    samples: tuple[SyntheticSample, ...]


def build_synthetic_dataset(
    case_name: str,
    *,
    n_samples: int,
    seed: int = 0,
    solver_name: str | None = None,
) -> SyntheticDataset:
    """Generate a small synthetic decision-focused learning dataset."""

    if n_samples <= 0:
        raise ValueError("n_samples must be positive")

    base_data = build_case(case_name)
    base_theta = investment_cost_vector(base_data)
    rng = np.random.default_rng(seed)
    samples: list[SyntheticSample] = []

    for _ in range(n_samples):
        load_growth = rng.uniform(-0.30, 0.45)
        peak_stress = rng.uniform(0.00, 0.55)
        renewable_quality = rng.uniform(0.10, 1.50)
        gen_cost_pressure = rng.uniform(0.55, 1.65)
        line_cost_pressure = rng.uniform(0.40, 1.80)

        features = np.array(
            [
                1.0,
                load_growth,
                peak_stress,
                renewable_quality,
                gen_cost_pressure,
                line_cost_pressure,
            ],
            dtype=float,
        )
        sample_data = _apply_feature_conditions(
            base_data,
            load_growth=load_growth,
            peak_stress=peak_stress,
            renewable_quality=renewable_quality,
            gen_cost_pressure=gen_cost_pressure,
            line_cost_pressure=line_cost_pressure,
        )
        true_theta = investment_cost_vector(sample_data).values
        target = solve_oracle(sample_data, true_theta, solver_name=solver_name)
        samples.append(
            SyntheticSample(
                features=features,
                data=sample_data,
                true_theta=true_theta,
                target_solution=target.solution,
                target_true_cost=target.true_total_cost,
            )
        )

    return SyntheticDataset(
        feature_names=(
            "bias",
            "load_growth",
            "peak_stress",
            "renewable_quality",
            "gen_cost_pressure",
            "line_cost_pressure",
        ),
        theta_names=base_theta.names,
        samples=tuple(samples),
    )


def _apply_feature_conditions(
    data: GtepData,
    *,
    load_growth: float,
    peak_stress: float,
    renewable_quality: float,
    gen_cost_pressure: float,
    line_cost_pressure: float,
) -> GtepData:
    scenarios: list[Scenario] = []
    for scenario in data.scenarios:
        scenario_peak = peak_stress if "high" in scenario.name else 0.4 * peak_stress
        if "low" in scenario.name:
            scenario_peak = -0.2 * peak_stress
        demand_scale = max(0.20, 1.0 + load_growth + scenario_peak)
        renewable_availability = {
            name: min(1.0, max(0.02, value * renewable_quality))
            for name, value in scenario.renewable_availability.items()
        }
        scenarios.append(
            replace(
                scenario,
                demand={
                    bus: demand_scale * demand
                    for bus, demand in scenario.demand.items()
                },
                renewable_availability=renewable_availability,
            )
        )

    candidate_generators = []
    for index, gen in enumerate(data.candidate_generators):
        if gen.renewable:
            quality_scale = max(0.20, 2.20 - 1.25 * renewable_quality)
            cost_scale = gen_cost_pressure * quality_scale
        else:
            if index == 0:
                location_scale = 1.15 - 0.85 * peak_stress + 0.30 * max(load_growth, 0.0)
            elif index == 1:
                location_scale = 0.70 + 1.45 * peak_stress
            else:
                location_scale = 1.40 - 0.70 * load_growth
            cost_scale = gen_cost_pressure * max(0.20, location_scale)
        candidate_generators.append(
            replace(
                gen,
                fixed_cost=gen.fixed_cost * cost_scale,
                capacity_cost=gen.capacity_cost * cost_scale,
            )
        )

    candidate_lines = []
    for index, line in enumerate(data.candidate_lines):
        if index == 2:
            location_scale = max(0.20, 1.60 - 1.55 * peak_stress)
        elif index == 0:
            location_scale = max(0.25, 1.20 - 0.80 * max(load_growth, 0.0))
        else:
            location_scale = 0.75 + 0.45 * peak_stress
        cost_scale = line_cost_pressure * location_scale
        candidate_lines.append(
            replace(
                line,
                fixed_cost=line.fixed_cost * cost_scale,
                capacity_cost=line.capacity_cost * cost_scale,
            )
        )

    return replace(
        data,
        candidate_generators=tuple(candidate_generators),
        candidate_lines=tuple(candidate_lines),
        scenarios=tuple(scenarios),
    )
