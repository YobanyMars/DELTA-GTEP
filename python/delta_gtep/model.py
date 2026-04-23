"""Pyomo model for the baseline two-stage stochastic GTEP problem."""

from __future__ import annotations

from dataclasses import dataclass

import pyomo.environ as pyo

from .data import GtepData


@dataclass(frozen=True)
class SolveResult:
    status: str
    termination: str
    objective: float
    investment_cost: float
    expected_operation_cost: float


def build_model(data: GtepData) -> pyo.ConcreteModel:
    """Build the baseline MILP."""

    model = pyo.ConcreteModel(name="baseline_gtep")

    existing_lines = {line.name: line for line in data.existing_lines}
    candidate_lines = {line.name: line for line in data.candidate_lines}
    all_lines = existing_lines | candidate_lines

    existing_generators = {gen.name: gen for gen in data.existing_generators}
    candidate_generators = {gen.name: gen for gen in data.candidate_generators}
    all_generators = existing_generators | candidate_generators
    scenarios = {scenario.name: scenario for scenario in data.scenarios}

    model.BUS = pyo.Set(initialize=data.buses)
    model.EXISTING_LINE = pyo.Set(initialize=tuple(existing_lines))
    model.CANDIDATE_LINE = pyo.Set(initialize=tuple(candidate_lines))
    model.LINE = pyo.Set(initialize=tuple(all_lines))
    model.EXISTING_GEN = pyo.Set(initialize=tuple(existing_generators))
    model.CANDIDATE_GEN = pyo.Set(initialize=tuple(candidate_generators))
    model.GEN = pyo.Set(initialize=tuple(all_generators))
    model.SCENARIO = pyo.Set(initialize=tuple(scenarios))

    model.build_gen = pyo.Var(model.CANDIDATE_GEN, within=pyo.Binary)
    model.build_line = pyo.Var(model.CANDIDATE_LINE, within=pyo.Binary)
    model.gen_capacity = pyo.Var(model.CANDIDATE_GEN, within=pyo.NonNegativeReals)
    model.line_capacity = pyo.Var(model.CANDIDATE_LINE, within=pyo.NonNegativeReals)

    model.dispatch = pyo.Var(model.SCENARIO, model.GEN, within=pyo.NonNegativeReals)
    model.flow = pyo.Var(model.SCENARIO, model.LINE)
    model.theta = pyo.Var(
        model.SCENARIO,
        model.BUS,
        bounds=(-data.angle_bound, data.angle_bound),
    )
    model.shed = pyo.Var(model.SCENARIO, model.BUS, within=pyo.NonNegativeReals)

    def candidate_gen_capacity_rule(m: pyo.ConcreteModel, gen_name: str) -> pyo.Expression:
        gen = candidate_generators[gen_name]
        return m.gen_capacity[gen_name] <= gen.capacity * m.build_gen[gen_name]

    model.candidate_gen_capacity_limit = pyo.Constraint(
        model.CANDIDATE_GEN,
        rule=candidate_gen_capacity_rule,
    )

    def candidate_line_capacity_rule(m: pyo.ConcreteModel, line_name: str) -> pyo.Expression:
        line = candidate_lines[line_name]
        return m.line_capacity[line_name] <= line.capacity * m.build_line[line_name]

    model.candidate_line_capacity_limit = pyo.Constraint(
        model.CANDIDATE_LINE,
        rule=candidate_line_capacity_rule,
    )

    def existing_gen_dispatch_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        gen_name: str,
    ) -> pyo.Expression:
        gen = existing_generators[gen_name]
        return m.dispatch[scenario_name, gen_name] <= gen.capacity

    model.existing_gen_dispatch_limit = pyo.Constraint(
        model.SCENARIO,
        model.EXISTING_GEN,
        rule=existing_gen_dispatch_rule,
    )

    def candidate_gen_dispatch_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        gen_name: str,
    ) -> pyo.Expression:
        gen = candidate_generators[gen_name]
        scenario = scenarios[scenario_name]
        availability = scenario.renewable_availability.get(gen_name, 1.0)
        return m.dispatch[scenario_name, gen_name] <= availability * m.gen_capacity[gen_name]

    model.candidate_gen_dispatch_limit = pyo.Constraint(
        model.SCENARIO,
        model.CANDIDATE_GEN,
        rule=candidate_gen_dispatch_rule,
    )

    def existing_line_flow_upper_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        line_name: str,
    ) -> pyo.Expression:
        return m.flow[scenario_name, line_name] <= existing_lines[line_name].capacity

    def existing_line_flow_lower_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        line_name: str,
    ) -> pyo.Expression:
        return -m.flow[scenario_name, line_name] <= existing_lines[line_name].capacity

    model.existing_line_flow_upper = pyo.Constraint(
        model.SCENARIO,
        model.EXISTING_LINE,
        rule=existing_line_flow_upper_rule,
    )
    model.existing_line_flow_lower = pyo.Constraint(
        model.SCENARIO,
        model.EXISTING_LINE,
        rule=existing_line_flow_lower_rule,
    )

    def candidate_line_flow_upper_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        line_name: str,
    ) -> pyo.Expression:
        return m.flow[scenario_name, line_name] <= m.line_capacity[line_name]

    def candidate_line_flow_lower_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        line_name: str,
    ) -> pyo.Expression:
        return -m.flow[scenario_name, line_name] <= m.line_capacity[line_name]

    model.candidate_line_flow_upper = pyo.Constraint(
        model.SCENARIO,
        model.CANDIDATE_LINE,
        rule=candidate_line_flow_upper_rule,
    )
    model.candidate_line_flow_lower = pyo.Constraint(
        model.SCENARIO,
        model.CANDIDATE_LINE,
        rule=candidate_line_flow_lower_rule,
    )

    def existing_dc_flow_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        line_name: str,
    ) -> pyo.Expression:
        line = existing_lines[line_name]
        return (
            m.flow[scenario_name, line_name]
            == line.susceptance
            * (m.theta[scenario_name, line.from_bus] - m.theta[scenario_name, line.to_bus])
        )

    model.existing_dc_flow = pyo.Constraint(
        model.SCENARIO,
        model.EXISTING_LINE,
        rule=existing_dc_flow_rule,
    )

    def candidate_dc_flow_upper_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        line_name: str,
    ) -> pyo.Expression:
        line = candidate_lines[line_name]
        big_m = 2.0 * line.susceptance * data.angle_bound
        dc_flow = line.susceptance * (
            m.theta[scenario_name, line.from_bus] - m.theta[scenario_name, line.to_bus]
        )
        return m.flow[scenario_name, line_name] - dc_flow <= big_m * (
            1 - m.build_line[line_name]
        )

    def candidate_dc_flow_lower_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        line_name: str,
    ) -> pyo.Expression:
        line = candidate_lines[line_name]
        big_m = 2.0 * line.susceptance * data.angle_bound
        dc_flow = line.susceptance * (
            m.theta[scenario_name, line.from_bus] - m.theta[scenario_name, line.to_bus]
        )
        return dc_flow - m.flow[scenario_name, line_name] <= big_m * (
            1 - m.build_line[line_name]
        )

    model.candidate_dc_flow_upper = pyo.Constraint(
        model.SCENARIO,
        model.CANDIDATE_LINE,
        rule=candidate_dc_flow_upper_rule,
    )
    model.candidate_dc_flow_lower = pyo.Constraint(
        model.SCENARIO,
        model.CANDIDATE_LINE,
        rule=candidate_dc_flow_lower_rule,
    )

    reference_bus = data.buses[0]

    def reference_angle_rule(m: pyo.ConcreteModel, scenario_name: str) -> pyo.Expression:
        return m.theta[scenario_name, reference_bus] == 0.0

    model.reference_angle = pyo.Constraint(model.SCENARIO, rule=reference_angle_rule)

    def power_balance_rule(
        m: pyo.ConcreteModel,
        scenario_name: str,
        bus: str,
    ) -> pyo.Expression:
        scenario = scenarios[scenario_name]
        generation = sum(
            m.dispatch[scenario_name, gen_name]
            for gen_name, gen in all_generators.items()
            if gen.bus == bus
        )
        outgoing = sum(
            m.flow[scenario_name, line_name]
            for line_name, line in all_lines.items()
            if line.from_bus == bus
        )
        incoming = sum(
            m.flow[scenario_name, line_name]
            for line_name, line in all_lines.items()
            if line.to_bus == bus
        )
        return generation + m.shed[scenario_name, bus] - scenario.demand[bus] == outgoing - incoming

    model.power_balance = pyo.Constraint(
        model.SCENARIO,
        model.BUS,
        rule=power_balance_rule,
    )

    model.investment_cost = pyo.Expression(
        expr=sum(
            candidate_generators[gen_name].fixed_cost * model.build_gen[gen_name]
            + candidate_generators[gen_name].capacity_cost * model.gen_capacity[gen_name]
            for gen_name in model.CANDIDATE_GEN
        )
        + sum(
            candidate_lines[line_name].fixed_cost * model.build_line[line_name]
            + candidate_lines[line_name].capacity_cost * model.line_capacity[line_name]
            for line_name in model.CANDIDATE_LINE
        )
    )

    def scenario_operation_cost(m: pyo.ConcreteModel, scenario_name: str) -> pyo.Expression:
        dispatch_cost = sum(
            all_generators[gen_name].variable_cost * m.dispatch[scenario_name, gen_name]
            for gen_name in m.GEN
        )
        shed_cost = data.shed_penalty * sum(m.shed[scenario_name, bus] for bus in m.BUS)
        return scenarios[scenario_name].probability * (dispatch_cost + shed_cost)

    model.expected_operation_cost = pyo.Expression(
        expr=sum(scenario_operation_cost(model, scenario_name) for scenario_name in model.SCENARIO)
    )
    model.total_cost = pyo.Objective(
        expr=model.investment_cost + model.expected_operation_cost,
        sense=pyo.minimize,
    )

    return model


def solve_model(model: pyo.ConcreteModel, solver_name: str | None = None) -> SolveResult:
    """Solve a Pyomo model and return the main cost components."""

    solver_candidates = (solver_name,) if solver_name else ("appsi_highs", "highs", "cbc", "glpk")
    solver = None
    for candidate in solver_candidates:
        if not candidate:
            continue
        candidate_solver = pyo.SolverFactory(candidate)
        if candidate_solver.available(False):
            solver = candidate_solver
            break

    if solver is None:
        candidates = ", ".join(name for name in solver_candidates if name)
        raise RuntimeError(f"No MILP solver is available. Tried: {candidates}")

    result = solver.solve(model)
    model.solutions.load_from(result)

    return SolveResult(
        status=f"{result.solver.status}",
        termination=f"{result.solver.termination_condition}",
        objective=pyo.value(model.total_cost),
        investment_cost=pyo.value(model.investment_cost),
        expected_operation_cost=pyo.value(model.expected_operation_cost),
    )


def summarize_solution(model: pyo.ConcreteModel) -> dict[str, object]:
    """Collect a compact solution summary for logging or downstream tests."""

    built_generators = {
        gen_name: {
            "build": round(pyo.value(model.build_gen[gen_name])),
            "capacity": _clean_float(pyo.value(model.gen_capacity[gen_name])),
        }
        for gen_name in model.CANDIDATE_GEN
    }
    built_lines = {
        line_name: {
            "build": round(pyo.value(model.build_line[line_name])),
            "capacity": _clean_float(pyo.value(model.line_capacity[line_name])),
        }
        for line_name in model.CANDIDATE_LINE
    }
    shed_by_scenario = {
        scenario_name: _clean_float(sum(pyo.value(model.shed[scenario_name, bus]) for bus in model.BUS))
        for scenario_name in model.SCENARIO
    }
    dispatch_by_scenario = {
        scenario_name: {
            gen_name: _clean_float(pyo.value(model.dispatch[scenario_name, gen_name]))
            for gen_name in model.GEN
        }
        for scenario_name in model.SCENARIO
    }

    return {
        "candidate_generators": built_generators,
        "candidate_lines": built_lines,
        "shed_by_scenario": shed_by_scenario,
        "dispatch_by_scenario": dispatch_by_scenario,
    }


def _clean_float(value: float, tolerance: float = 1e-7) -> float:
    """Remove tiny numerical noise from solver output summaries."""

    if abs(value) <= tolerance:
        return 0.0
    nearest_integer = round(value)
    if abs(value - nearest_integer) <= tolerance:
        return float(nearest_integer)
    return round(value, 10)
