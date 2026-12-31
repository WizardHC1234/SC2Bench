"""Optimistic Terran queue bounds from the opening and previous milestones."""
from collections import defaultdict
from functools import cache
from math import ceil, floor

from sc2bench_env.catalog.knowledge import primary_unit, upgrade_row
from sc2bench_env.catalog.prerequisites import prerequisite_keys
from sc2bench_env.catalog.registry import get_target


def _queue_finish(jobs, slots, previous):
    """After each prerequisite time, fit all work that must still be outstanding."""
    bound = 0
    for start, duration, _, _ in jobs:
        work = sum(d * n for t, d, n, _ in jobs if t >= start)
        long_jobs = sum(n for t, d, n, _ in jobs if t >= start and d >= duration)
        bound = max(bound, start + work / slots, start + ceil(long_jobs / slots) * duration)
    if previous:
        # One job per slot may already be almost complete at the previous snapshot.
        # Give those jobs their entire duration for free, most expensive first.
        credit = slots
        work = 0
        for _, duration, _, delta in sorted(jobs, key=lambda job: -job[1]):
            free = min(delta, credit)
            work += (delta - free) * duration
            credit -= free
        bound = max(bound, previous.seconds + work / slots)
    return bound


def _interval_finish(prior, slots, ready, pending):
    """Credit at most one unfinished job per slot ready at the earlier time."""
    jobs = []
    for duration, count in sorted(pending, reverse=True):
        free = min(count, ready)
        ready -= free
        if count > free:
            jobs.append((prior.seconds, duration, count - free, 0))
    return _queue_finish(jobs, slots, None)


def research_issues(milestones) -> list[str]:
    """Check every research interval so intermediate rows cannot reset queue work."""
    issues = []
    queues = defaultdict(dict)
    for index, row in enumerate(milestones):
        changed = set()
        for name in row.production:
            if index and name in milestones[index - 1].production:
                continue
            spec = get_target(name, race="terran")
            if spec.action == "research":
                queues[spec.produced_at][name] = upgrade_row("terran", name)["research_time_seconds"]
                changed.add(spec.produced_at)
        for producer in sorted(changed):
            slots = row.production.get(producer, 0)
            earliest = 0
            for prior in reversed(milestones[:index]):
                ready = prior.production.get(producer, 0)
                slots = max(slots, ready)  # Optimistically use peak capacity throughout.
                if not slots:
                    continue
                pending = ((d, 1) for name, d in queues[producer].items() if name not in prior.production)
                earliest = max(earliest, _interval_finish(prior, slots, ready, pending))
            if floor(earliest) > row.seconds:
                issues.append(f"{row.seconds // 60}:{row.seconds % 60:02d}: {producer} research "
                              f"cannot finish before {floor(earliest) // 60}:{floor(earliest) % 60:02d}.")
    return issues


def _training_slots(row, producer, lab):
    if producer == "command_center":
        return row.bases  # Includes the upgraded forms.
    if lab:
        return row.production.get(producer + "_techlab", 0)
    return row.production.get(producer, 0) + row.production.get(producer + "_reactor", 0)


def production_issues(milestones) -> list[str]:
    """Bound each training queue and its Tech Lab subset over all milestone intervals."""
    issues, inventories = [], []
    queues = defaultdict(dict)
    for row in milestones:
        units = {**row.units, "scv": row.workers}
        # Hellions and Hellbats can change form without occupying a production slot.
        if "hellbat" in units:
            units["hellion"] = units.get("hellion", 0) + units.pop("hellbat")
        for name in units:
            spec = get_target(name, race="terran")
            if spec.mechanism != "queue":
                continue
            producer = spec.produced_at
            duration = primary_unit("terran", name)["build_time_seconds"]
            queues[producer, False][name] = duration
            if producer + "_techlab" in spec.prerequisites:
                queues[producer, True][name] = duration

        bounds = {}
        for (producer, lab), times in queues.items():
            slots = _training_slots(row, producer, lab)
            earliest = 0
            for prior, old in reversed(inventories):
                ready = _training_slots(prior, producer, lab)
                slots = max(slots, ready)  # Allow all later capacity immediately.
                if not slots:
                    continue
                pending = ((d, units[name] - old.get(name, 0)) for name, d in times.items()
                           if units.get(name, 0) > old.get(name, 0))
                earliest = max(earliest, _interval_finish(prior, slots, ready, pending))
            if floor(earliest) > row.seconds:
                bounds[producer] = max(bounds.get(producer, (0, False)), (floor(earliest), lab))
        for producer, (end, lab) in bounds.items():
            label = producer + (" with tech lab" if lab else "")
            issues.append(f"{row.seconds // 60}:{row.seconds % 60:02d}: {label} queue "
                          f"cannot finish before {end // 60}:{end % 60:02d}.")
        inventories.append((row, units))
    return issues


def timing_issues(current, *, opening=None, previous=None) -> list[str]:
    """Assume unlimited resources, parallel construction and no losses or travel."""
    race, base, worker, gas = "terran", "command_center", "scv", "refinery"
    production = current.production
    opening = opening or {}
    economy_start = opening.get("economy", {})
    initial = {**opening.get("ready_buildings", {}), **opening.get("army", {}), **opening.get("support", {})}
    initial[worker] = opening.get("workers", {}).get(worker, economy_start.get("worker_count", 12))
    initial.setdefault(gas, economy_start.get("gas_sites_operational") or 0)

    def existing(name):
        return sum(initial.get(key, 0) for key in prerequisite_keys(name, race=race))

    if not existing(base):
        initial[base] = economy_start.get("bases_ready") or 1
    targets = {**production, **current.units, base: current.bases, worker: current.workers, gas: current.gas}
    prior = {**previous.production, **previous.units, worker: previous.workers} if previous else {}

    @cache
    def timing(name):
        spec = get_target(name, race=race)
        requirements = (*spec.prerequisites, spec.morph_from)
        start = max((ready(req) for req in requirements if req), default=0)
        # Per-job rounding can overstate the time for a long queue of Marines.
        if spec.action == "research":
            duration = upgrade_row(race, name)["research_time_seconds"]
        else:
            duration = primary_unit(race, name)["build_time_seconds"]
        return spec, start, duration

    def ready(name):
        if existing(name):
            return 0
        _, start, duration = timing(name)
        return start + duration

    queues, restricted = defaultdict(list), defaultdict(list)
    bounds = {}
    for name, count in targets.items():
        count -= existing(name)
        if count <= 0:
            continue
        spec, start, duration = timing(name)
        producer = spec.produced_at
        delta = max(0, targets[name] - prior.get(name, 0))
        if name == base or spec.action == "morph_townhall":
            # Each additional base is unavailable while building. Upgrading
            # a base also occupies one slot, independently of the other bases.
            producer = base
            # A new base may have been under construction at the last milestone.
            if name == base:
                delta = 0
        elif spec.kind == "addon":
            # A Reactor blocks its host and its future extra slot until ready.
            if name.endswith("_reactor"):
                count *= 2
                delta *= 2
        elif spec.action != "research" and spec.mechanism != "queue":
            bounds[name] = start + duration
            continue
        job = (start, duration, count, delta)
        queues[producer].append(job)
        if producer + "_techlab" in spec.prerequisites:
            restricted[producer].append(job)

    for producer, jobs in queues.items():
        slots = targets.get(producer, 0)
        reactor = producer + "_reactor"
        slots = max(slots, existing(producer)) + max(production.get(reactor, 0), initial.get(reactor, 0))
        if not slots:
            continue  # Missing prerequisites are reported by the caller.
        bound = _queue_finish(jobs, slots, previous)
        label = producer
        lab = producer + "_techlab"
        labs = max(production.get(lab, 0), initial.get(lab, 0))
        if labs and producer in restricted:
            lab_bound = _queue_finish(restricted[producer], labs, previous)
            if lab_bound >= bound:
                label, bound = producer + " with tech lab", lab_bound
        bounds[label + " queue"] = bound

    return [
        f"{label} cannot finish before {floor(bound) // 60}:{floor(bound) % 60:02d}."
        for label, bound in bounds.items() if floor(bound) > current.seconds
    ]
