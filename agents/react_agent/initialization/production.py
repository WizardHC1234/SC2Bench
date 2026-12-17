"""Arithmetic for a proposed batch of work in the bound game version."""
from collections import Counter

from sc2bench_env.catalog.knowledge import upgrade_row
from sc2bench_env.catalog.registry import get_target
from sc2bench_env.interface.tools import ToolSpec


_ACTIONS = {
    "units": ("train",),
    "buildings": ("build", "morph_townhall"),
    "research": ("research",),
}


def production_spec():
    return ToolSpec(
        name="calculate_production", kind="read",
        description=(
            "Total the direct costs, additional supply and production workload of a proposed batch. "
            "Pass target names mapped to positive counts for your race, with 1 per upgrade. "
            "Include only new work for the interval. Prerequisites and morph sources cost extra "
            "unless listed. Workload is cumulative base time before parallelism."
        ),
        parameters={
            "type": "object", "additionalProperties": False, "minProperties": 1,
            "properties": {key: {
                "type": "object",
                "additionalProperties": {"type": "integer", "minimum": 1},
            } for key in _ACTIONS},
        },
    )


def calculate_production(arguments, race):
    """Use catalog button costs. Keep independent construction and morph times out of queue totals."""
    minerals = gas = supply = 0
    workload = Counter()
    items = {}
    for group, requested in arguments.items():
        for name, count in requested.items():
            if type(count) is not int or count < 1:
                raise ValueError(f"{name} needs a positive integer count")
            spec = get_target(name, race=race)
            if not spec or spec.action not in _ACTIONS[group] or not spec.executable:
                raise ValueError(f"Unknown or unavailable {group} target for {race}: {name}")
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
            if batch > 1:
                item["batches"] = jobs
            if spec.action == "research" or spec.mechanism == "queue":
                producer = spec.produced_at
                if producer + "_techlab" in spec.prerequisites:
                    producer += " with tech lab"
                item["producer"] = producer
                workload[producer] += seconds
            else:
                item["mechanism"] = spec.mechanism
                if spec.morph_from:
                    item["source"] = spec.morph_from
            items[spec.name] = item
    if not items:
        raise ValueError("Provide at least one unit, building or research target with a count")
    return {
        "minerals": minerals, "gas": gas, "additional_supply": supply,
        "queue_work_seconds": dict(workload), "items": items,
    }
