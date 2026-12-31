"""Arithmetic for a proposed batch of work in the bound game version."""
from collections import Counter
from collections.abc import Mapping
from math import ceil

from sc2bench_env.catalog.aliases import normalize_target_aliases
from sc2bench_env.catalog.knowledge import food_provided, upgrade_row
from sc2bench_env.catalog.registry import get_target
from sc2bench_env.interface.tools import ToolSpec
from sc2bench_env.runtime.query_tools import close_names


_ACTIONS = {
    "units": ("train",),
    "buildings": ("build", "morph_townhall"),
    "research": ("research",),
}
_TECH_LAB = " with tech lab"


def production_spec():
    counts = {"type": "object", "additionalProperties": {"type": "integer", "minimum": 1}}
    return ToolSpec(
        name="calculate_production", kind="read",
        description=(
            "Total direct costs, supply used, new supply capacity before the 200 cap, and production workload. "
            "Pass target names mapped to positive counts for your race, with 1 per upgrade. "
            "Include only new work for the interval. Prerequisites and morph sources cost extra "
            "unless listed. Workload is cumulative base time before parallelism. "
            "Use window_seconds for lower bounds on required slots. Map queue names to ready_slots "
            "available throughout the interval to estimate minimum time and deficits. "
            "'barracks' includes 'barracks with tech lab' training slots. 'barracks_techlab' is a separate "
            "research queue. Bounds assume ready prerequisites and base production speed."
        ),
        parameters={
            "type": "object", "additionalProperties": False, "minProperties": 1,
            "properties": {
                **{key: counts for key in _ACTIONS},
                "ready_slots": {**counts, "minProperties": 1},
                "window_seconds": {"type": "integer", "minimum": 1},
            },
        },
    )


def _queue_bounds(items, workload, slots, window):
    if window is not None and (type(window) is not int or window <= 0):
        raise ValueError("window_seconds must be a positive integer")
    if slots is None and window is not None:
        slots = {}
    elif not isinstance(slots, Mapping) or not slots:
        raise ValueError("Provide the number of ready slots by queue")
    for producer, count in slots.items():
        if type(count) is not int or count < 1:
            raise ValueError(f"{producer} needs a positive integer slot count")

    # A model may list its entire production capacity, including idle facilities.
    queues = dict.fromkeys([*workload, *(p for p in slots if p + _TECH_LAB in workload)])
    unmatched = sorted(slots.keys() - queues.keys())
    if slots and len(unmatched) == len(slots) and window is None:
        raise ValueError(f"No matching slots. Choose from queue_work_seconds {list(workload)}")
    bounds = {}
    for producer in queues:
        count = slots.get(producer)
        if count is None and window is None:
            continue
        restricted = producer + _TECH_LAB
        if count is not None and slots.get(restricted, 0) > count:
            raise ValueError(f"{producer} slots must include all {restricted} slots")
        work = workload[producer] + workload[restricted]
        jobs = sorted(
            (item["base_seconds_each_job"], item.get("batches", item["count"]))
            for item in items.values() if item.get("producer") in (producer, restricted)
        )
        # The k longest jobs each need at least the k-th longest duration.
        # Bound either time (known slots) or slots (known time), never both by assumption.
        if count is None and jobs[-1][0] > window:
            bounds[producer] = {"single_job_exceeds_window_by_seconds": jobs[-1][0] - window}
            continue
        lower = ceil(work / (count or window))
        k = 0
        for duration, quantity in reversed(jobs):
            k += quantity
            if duration > 0:
                bound = ceil(k / count) * duration if count else ceil(k / (window // duration))
                lower = max(lower, bound)
        if count is None:
            bounds[producer] = {"min_slots": lower}
            continue
        bounds[producer] = {"min_seconds": lower}
        if window is not None:
            bounds[producer]["min_deficit_seconds"] = max(0, lower - window)
    return bounds, unmatched


def calculate_production(arguments, race):
    """Use catalog button costs. Keep independent construction and morph times out of queue totals."""
    minerals = gas = supply = capacity = 0
    workload = Counter()
    items = {}
    for group, requested in arguments.items():
        if group in ("ready_slots", "window_seconds"):
            continue
        for name, count in requested.items():
            if type(count) is not int or count < 1:
                raise ValueError(f"{name} needs a positive integer count")
            entry, _ = normalize_target_aliases({"action": _ACTIONS[group][0], "target": name}, race=race)
            spec = get_target(entry["target"], race=race)
            if not spec or spec.action not in _ACTIONS[group] or not spec.executable:
                candidates = close_names(race, name, group.removesuffix("s"))[:3]
                hint = f" Similar names: {', '.join(candidates)}." if candidates else ""
                raise ValueError(f"Unknown or unavailable {group} target for {race}: {name}." + hint)
            if spec.name in items:
                raise ValueError(f"Duplicate target: {spec.name}")
            if group == "research":
                if count != 1 or upgrade_row(race, spec.name) is None:
                    raise ValueError(f"Use one available upgrade per research target: {name}")

            batch = spec.production_batch_size
            jobs = (count + batch - 1) // batch
            produced = jobs * batch
            minerals += produced * spec.minerals
            gas += produced * spec.vespene
            # Catalog resource costs are per unit, supply is per production command.
            supply += jobs * spec.supply
            seconds = round(jobs * spec.base_time_seconds, 2)
            item = {"count": produced, "base_seconds_each_job": spec.base_time_seconds}
            # A morph replaces the old form, e.g. a Lair retains its Hatchery's supply.
            if spec.action != "research":
                source = spec.morph_from or (spec.produced_at if spec.mechanism == "unit_morph" else "")
                provided = food_provided(race, spec.name)
                if source:
                    provided -= food_provided(race, source)
                if provided:
                    item["added_supply_capacity"] = produced * provided
                    capacity += produced * provided
            if spec.prerequisites:
                item["prerequisites"] = list(spec.prerequisites)
            if batch > 1:
                item["batches"] = jobs
            if spec.action == "research" or spec.mechanism == "queue":
                producer = spec.produced_at
                if producer + "_techlab" in spec.prerequisites:
                    producer += _TECH_LAB
                item["producer"] = producer
                workload[producer] += seconds
            else:
                item["mechanism"] = spec.mechanism
                if spec.morph_from:
                    item["source"] = spec.morph_from
            items[spec.name] = item
    if not items:
        raise ValueError("Provide at least one unit, building or research target with a count")
    result = {
        "minerals": minerals, "gas": gas, "additional_supply": supply, "added_supply_capacity": capacity,
        "queue_work_seconds": dict(workload), "items": items,
    }
    if "ready_slots" in arguments or "window_seconds" in arguments:
        result["queue_bounds"], unmatched = _queue_bounds(
            items, workload, arguments.get("ready_slots"), arguments.get("window_seconds")
        )
        if unmatched:
            result["unmatched_slot_labels"] = unmatched
    return result
