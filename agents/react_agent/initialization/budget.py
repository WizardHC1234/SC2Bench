"""Incremental direct costs of completed Terran milestones."""
from collections import Counter

from sc2bench_env.catalog.prerequisites import prerequisite_keys
from sc2bench_env.catalog.registry import get_target

from .production import calculate_production

_GAS_PER_REFINERY_MINUTE = 156  # economy.md, three gas workers


def _opening(state):
    economy = state.get("economy", {})
    buildings = state.get("ready_buildings", {})
    workers = state.get("workers", {}).get("scv", economy.get("worker_count"))
    bases = economy.get("bases_ready") or sum(
        buildings.get(name, 0) for name in prerequisite_keys("command_center", race="terran")
    )
    gas = economy.get("gas_sites_operational")
    if gas is None and "ready_buildings" in state:
        gas = buildings.get("refinery", 0)
    if workers is None or not bases or gas is None:
        return None
    # A base contributes its original CC cost once, plus any subsequent morph.
    initial = Counter({**buildings, **state.get("army", {}), **state.get("support", {})})
    initial["scv"], initial["command_center"], initial["refinery"] = workers, bases, gas
    return initial


def _cost(added):
    if not added:
        return 0, 0
    groups = {"train": "units", "research": "research", "build": "buildings", "morph_townhall": "buildings"}
    batch = {}
    for name, count in added.items():
        group = groups[get_target(name, race="terran").action]
        batch.setdefault(group, {})[name] = count
    cost = calculate_production(batch, "terran")
    return cost["minerals"], cost["gas"]


def interval_budget(rows, match):
    """Compare cumulative inventories. Completion costs need not equal payments during that interval."""
    match = match or {}
    openings = match.get("starting_state_by_map") or {"": match.get("starting_state")}
    states = [state or {} for state in openings.values()]
    starts = [_opening(state) for state in states]
    previous = starts[0] if all(s == starts[0] for s in starts) else None
    balances = {s.get("economy", {}).get("vespene") for s in states}
    available = balances.pop() if previous is not None and len(balances) == 1 else None
    costs, notes = [], []
    elapsed = spent = 0
    for row in rows:
        current = Counter({**row.units, **row.production, "scv": row.workers,
                           "command_center": row.bases, "refinery": row.gas})
        if previous is not None and row.seconds > elapsed:
            minerals, gas = _cost(current - previous)
            end = f"{row.seconds // 60}:{row.seconds % 60:02d}"
            costs.append({"end": end, "minerals": minerals, "gas": gas})
            if available is not None:
                # Credit even newly completed refineries for the entire interval.
                refineries = max(previous["refinery"], row.gas)
                available += refineries * _GAS_PER_REFINERY_MINUTE * (row.seconds - elapsed) / 60
                spent += gas
                if spent > available and not notes:
                    notes.append(f"{end}: cumulative gas cost {spent} exceeds estimated {available:.0f} "
                                 f"available with fully staffed refineries at {_GAS_PER_REFINERY_MINUTE} gas/min each.")
        previous, elapsed = current, row.seconds
    result = {"interval_costs": costs} if costs else {}
    if notes:
        result["budget_notes"] = notes
    return result
