"""Data builders for the baseline GTEP optimization model."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from math import isfinite, sqrt

SUPPORTED_CASES = ("toy", "ieee14", "ieee30", "ieee39", "ieee57", "ieee118", "ieee300")
PANDAPOWER_CASES = {
    "ieee14": "case14",
    "case14": "case14",
    "ieee30": "case30",
    "case30": "case30",
    "ieee39": "case39",
    "case39": "case39",
    "ieee57": "case57",
    "case57": "case57",
    "ieee118": "case118",
    "case118": "case118",
    "ieee300": "case300",
    "case300": "case300",
}


@dataclass(frozen=True)
class Line:
    name: str
    from_bus: str
    to_bus: str
    susceptance: float
    capacity: float
    fixed_cost: float = 0.0
    capacity_cost: float = 0.0


@dataclass(frozen=True)
class Generator:
    name: str
    bus: str
    variable_cost: float
    capacity: float
    fixed_cost: float = 0.0
    capacity_cost: float = 0.0
    renewable: bool = False


@dataclass(frozen=True)
class Scenario:
    name: str
    probability: float
    demand: dict[str, float]
    renewable_availability: dict[str, float]


@dataclass(frozen=True)
class GtepData:
    buses: tuple[str, ...]
    existing_lines: tuple[Line, ...]
    candidate_lines: tuple[Line, ...]
    existing_generators: tuple[Generator, ...]
    candidate_generators: tuple[Generator, ...]
    scenarios: tuple[Scenario, ...]
    shed_penalty: float
    angle_bound: float


def build_toy_case() -> GtepData:
    """Return a small, deterministic GTEP instance for baseline testing."""

    buses = ("B1", "B2", "B3", "B4")

    existing_lines = (
        Line("L12", "B1", "B2", susceptance=10.0, capacity=70.0),
        Line("L23", "B2", "B3", susceptance=8.0, capacity=55.0),
        Line("L34", "B3", "B4", susceptance=7.0, capacity=45.0),
    )

    candidate_lines = (
        Line(
            "CL13",
            "B1",
            "B3",
            susceptance=9.0,
            capacity=80.0,
            fixed_cost=500.0,
            capacity_cost=18.0,
        ),
        Line(
            "CL24",
            "B2",
            "B4",
            susceptance=8.0,
            capacity=70.0,
            fixed_cost=420.0,
            capacity_cost=16.0,
        ),
    )

    existing_generators = (
        Generator("G1", "B1", variable_cost=22.0, capacity=95.0),
        Generator("G2", "B2", variable_cost=35.0, capacity=45.0),
    )

    candidate_generators = (
        Generator(
            "CG4",
            "B4",
            variable_cost=28.0,
            capacity=80.0,
            fixed_cost=650.0,
            capacity_cost=34.0,
        ),
        Generator(
            "RW3",
            "B3",
            variable_cost=3.0,
            capacity=65.0,
            fixed_cost=500.0,
            capacity_cost=42.0,
            renewable=True,
        ),
    )

    scenarios = (
        Scenario(
            "normal",
            probability=0.45,
            demand={"B1": 20.0, "B2": 35.0, "B3": 42.0, "B4": 38.0},
            renewable_availability={"RW3": 0.60},
        ),
        Scenario(
            "high_load_low_wind",
            probability=0.35,
            demand={"B1": 26.0, "B2": 48.0, "B3": 58.0, "B4": 57.0},
            renewable_availability={"RW3": 0.20},
        ),
        Scenario(
            "low_load_high_wind",
            probability=0.20,
            demand={"B1": 17.0, "B2": 28.0, "B3": 32.0, "B4": 30.0},
            renewable_availability={"RW3": 0.85},
        ),
    )

    return GtepData(
        buses=buses,
        existing_lines=existing_lines,
        candidate_lines=candidate_lines,
        existing_generators=existing_generators,
        candidate_generators=candidate_generators,
        scenarios=scenarios,
        shed_penalty=2_500.0,
        angle_bound=10.0,
    )


def build_ieee14_case() -> GtepData:
    """Build a deterministic IEEE 14-bus planning instance from pandapower."""

    return build_pandapower_case("case14")


def build_pandapower_case(case_name: str) -> GtepData:
    """Build a deterministic planning instance from a pandapower test case.

    The network topology, existing branches, base loads, and existing generators
    come from pandapower. Candidate assets and stochastic
    scenarios are generated deterministically so the baseline remains fully
    reproducible.
    """

    import pandapower.networks as pn

    normalized = case_name.lower()
    if normalized not in PANDAPOWER_CASES:
        supported = ", ".join(SUPPORTED_CASES)
        raise ValueError(f"Unknown pandapower case {case_name!r}. Supported: {supported}")

    net = getattr(pn, PANDAPOWER_CASES[normalized])()
    base_mva = float(net.sn_mva)
    active_buses = tuple(int(idx) for idx, row in net.bus.iterrows() if bool(row.in_service))
    bus_names = {idx: _bus_name(net, idx) for idx in active_buses}
    buses = tuple(bus_names[idx] for idx in active_buses)

    base_demand = _load_by_bus(net, bus_names)
    existing_lines = _existing_branches_from_pandapower(net, bus_names, base_mva)
    existing_generators = _existing_generators_from_pandapower(net, bus_names, base_demand)
    candidate_generators = _candidate_generators_from_loads(base_demand, n_buses=len(buses))
    candidate_lines = _candidate_lines_from_topology(
        net,
        bus_names,
        existing_lines,
        n_buses=len(buses),
    )
    scenarios = _planning_scenarios(base_demand, candidate_generators)

    return GtepData(
        buses=buses,
        existing_lines=existing_lines,
        candidate_lines=candidate_lines,
        existing_generators=existing_generators,
        candidate_generators=candidate_generators,
        scenarios=scenarios,
        shed_penalty=2_500.0,
        angle_bound=10.0,
    )


def build_case(case_name: str) -> GtepData:
    """Build a named baseline instance."""

    normalized = case_name.lower()
    if normalized == "toy":
        return build_toy_case()
    if normalized in PANDAPOWER_CASES:
        return build_pandapower_case(normalized)
    supported = ", ".join(SUPPORTED_CASES)
    raise ValueError(f"Unknown case {case_name!r}. Supported: {supported}.")


def _bus_name(net, bus_idx: int) -> str:
    raw_name = net.bus.at[bus_idx, "name"]
    if raw_name is None:
        return f"B{bus_idx + 1}"
    try:
        return f"B{int(raw_name)}"
    except (TypeError, ValueError):
        return f"B{raw_name}"


def _load_by_bus(net, bus_names: dict[int, str]) -> dict[str, float]:
    demand = {bus_name: 0.0 for bus_name in bus_names.values()}
    for _, load in net.load.iterrows():
        if not bool(load.in_service):
            continue
        bus = int(load.bus)
        if bus not in bus_names:
            continue
        demand[bus_names[bus]] += float(load.p_mw) * float(load.scaling)
    return demand


def _existing_branches_from_pandapower(net, bus_names: dict[int, str], base_mva: float) -> tuple[Line, ...]:
    branches: list[Line] = []

    for idx, line in net.line.iterrows():
        if not bool(line.in_service):
            continue
        from_bus = int(line.from_bus)
        to_bus = int(line.to_bus)
        if from_bus not in bus_names or to_bus not in bus_names:
            continue
        branches.append(
            Line(
                name=f"L{idx + 1}_{bus_names[from_bus]}_{bus_names[to_bus]}",
                from_bus=bus_names[from_bus],
                to_bus=bus_names[to_bus],
                susceptance=_line_susceptance(net, line, from_bus, base_mva),
                capacity=_line_capacity(net, line, from_bus),
            )
        )

    for idx, trafo in net.trafo.iterrows():
        if not bool(trafo.in_service):
            continue
        hv_bus = int(trafo.hv_bus)
        lv_bus = int(trafo.lv_bus)
        if hv_bus not in bus_names or lv_bus not in bus_names:
            continue
        branches.append(
            Line(
                name=f"T{idx + 1}_{bus_names[hv_bus]}_{bus_names[lv_bus]}",
                from_bus=bus_names[hv_bus],
                to_bus=bus_names[lv_bus],
                susceptance=_trafo_susceptance(trafo, base_mva),
                capacity=_trafo_capacity(trafo),
            )
        )

    return tuple(branches)


def _line_susceptance(net, line, from_bus: int, base_mva: float) -> float:
    x_ohm = float(line.x_ohm_per_km) * float(line.length_km)
    vn_kv = float(net.bus.at[from_bus, "vn_kv"])
    z_base = vn_kv**2 / base_mva
    x_pu = x_ohm / z_base
    if x_pu <= 0:
        return 1.0
    return 1.0 / x_pu


def _line_capacity(net, line, from_bus: int) -> float:
    max_i_ka = float(line.max_i_ka)
    loading = float(line.max_loading_percent) / 100.0
    vn_kv = float(net.bus.at[from_bus, "vn_kv"])
    thermal_mva = sqrt(3.0) * vn_kv * max_i_ka * loading
    if not isfinite(thermal_mva) or thermal_mva <= 0:
        return 100.0
    return min(thermal_mva, 100.0)


def _trafo_susceptance(trafo, base_mva: float) -> float:
    own_base_x_pu = float(trafo.vk_percent) / 100.0
    system_base_x_pu = own_base_x_pu * base_mva / float(trafo.sn_mva)
    if system_base_x_pu <= 0:
        return 1.0
    return 1.0 / system_base_x_pu


def _trafo_capacity(trafo) -> float:
    loading = float(trafo.max_loading_percent) / 100.0
    thermal_mva = float(trafo.sn_mva) * loading
    if not isfinite(thermal_mva) or thermal_mva <= 0:
        return 100.0
    return min(thermal_mva, 100.0)


def _existing_generators_from_pandapower(
    net,
    bus_names: dict[int, str],
    base_demand: dict[str, float],
) -> tuple[Generator, ...]:
    generators: list[Generator] = []
    total_load = sum(base_demand.values())

    for idx, ext_grid in net.ext_grid.iterrows():
        if not bool(ext_grid.in_service):
            continue
        bus = int(ext_grid.bus)
        if bus not in bus_names:
            continue
        max_p = _positive_or_default(ext_grid.max_p_mw, total_load)
        generators.append(
            Generator(
                name=f"EG{idx + 1}_{bus_names[bus]}",
                bus=bus_names[bus],
                variable_cost=20.0,
                capacity=min(max_p, 0.90 * total_load),
            )
        )

    generator_costs = (24.0, 28.0, 34.0, 38.0, 42.0)
    for idx, gen in net.gen.iterrows():
        if not bool(gen.in_service):
            continue
        bus = int(gen.bus)
        if bus not in bus_names:
            continue
        scheduled = max(float(gen.p_mw), 0.0)
        max_p = _positive_or_default(gen.max_p_mw, max(scheduled, 20.0))
        capacity = max(scheduled * 1.25, min(max_p, 25.0))
        generators.append(
            Generator(
                name=f"G{idx + 1}_{bus_names[bus]}",
                bus=bus_names[bus],
                variable_cost=generator_costs[idx % len(generator_costs)],
                capacity=capacity,
            )
        )

    return tuple(generators)


def _candidate_generators_from_loads(
    base_demand: dict[str, float],
    *,
    n_buses: int,
) -> tuple[Generator, ...]:
    load_buses = sorted(
        ((bus, demand) for bus, demand in base_demand.items() if demand > 0),
        key=lambda item: item[1],
        reverse=True,
    )
    total_load = sum(base_demand.values())
    n_conventional = max(3, min(12, n_buses // 10 + 2, len(load_buses) - 1))
    n_renewable = max(1, min(5, n_buses // 45 + 1, len(load_buses) - n_conventional))
    conventional_buses = [bus for bus, _ in load_buses[:n_conventional]]
    renewable_buses = [
        bus
        for bus, _ in load_buses[-n_renewable:]
    ]

    candidates: list[Generator] = []
    base_candidate_capacity = max(80.0, 0.18 * total_load)
    for idx, bus in enumerate(conventional_buses, start=1):
        capacity = base_candidate_capacity + 8.0 * min(idx, 6)
        candidates.append(
            Generator(
                name=f"CG{idx}_{bus}",
                bus=bus,
                variable_cost=30.0 + 3.0 * idx,
                capacity=capacity,
                fixed_cost=550.0 + 60.0 * idx,
                capacity_cost=30.0 + 2.0 * idx,
            )
        )

    for idx, bus in enumerate(renewable_buses, start=1):
        candidates.append(
            Generator(
                name=f"RW{idx}_{bus}",
                bus=bus,
                variable_cost=4.0,
                capacity=max(70.0, 0.14 * total_load) + 5.0 * idx,
                fixed_cost=700.0 + 40.0 * idx,
                capacity_cost=42.0,
                renewable=True,
            )
        )
    return tuple(candidates)


def _candidate_lines_from_topology(
    net,
    bus_names: dict[int, str],
    existing_lines: tuple[Line, ...],
    *,
    n_buses: int,
) -> tuple[Line, ...]:
    existing_pairs = {
        frozenset((line.from_bus, line.to_bus))
        for line in existing_lines
    }
    load_by_bus = _load_by_bus(net, bus_names)
    load_buses = [
        bus
        for bus, demand in sorted(load_by_bus.items(), key=lambda item: item[1], reverse=True)
        if demand > 0
    ]
    median_susceptance = sorted(line.susceptance for line in existing_lines)[len(existing_lines) // 2]
    max_candidates = max(4, min(20, n_buses // 6 + 3))
    candidate_capacity = max(100.0, 0.12 * sum(load_by_bus.values()))

    candidates: list[Line] = []
    for left, right in combinations(load_buses, 2):
        if frozenset((left, right)) in existing_pairs:
            continue
        candidates.append(
            Line(
                name=f"CL{len(candidates) + 1}_{left}_{right}",
                from_bus=left,
                to_bus=right,
                susceptance=median_susceptance,
                capacity=candidate_capacity,
                fixed_cost=350.0 + 25.0 * len(candidates),
                capacity_cost=12.0,
            )
        )
        if len(candidates) == max_candidates:
            break

    return tuple(candidates)


def _planning_scenarios(
    base_demand: dict[str, float],
    candidate_generators: tuple[Generator, ...],
) -> tuple[Scenario, ...]:
    renewable_names = tuple(gen.name for gen in candidate_generators if gen.renewable)

    def availability(value: float) -> dict[str, float]:
        return {name: value for name in renewable_names}

    return (
        Scenario(
            "normal",
            probability=0.45,
            demand={bus: value for bus, value in base_demand.items()},
            renewable_availability=availability(0.55),
        ),
        Scenario(
            "high_load_low_wind",
            probability=0.35,
            demand={bus: 1.55 * value for bus, value in base_demand.items()},
            renewable_availability=availability(0.15),
        ),
        Scenario(
            "low_load_high_wind",
            probability=0.20,
            demand={bus: 0.80 * value for bus, value in base_demand.items()},
            renewable_availability=availability(0.85),
        ),
    )


def _positive_or_default(value, default: float) -> float:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if not isfinite(numeric) or numeric <= 0:
        return default
    return numeric
