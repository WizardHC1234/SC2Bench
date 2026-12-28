"""Queries that combine the client snapshot with the action catalog.

catalog.knowledge does not import the registry. Callers that need both come here.
"""
from __future__ import annotations


import difflib
import heapq
from typing import Any, Dict, List, Mapping, Optional, Sequence

from sc2bench_env.catalog import knowledge
from sc2bench_env.catalog.prerequisites import prerequisite_keys
from sc2bench_env.catalog.registry import get_catalog, get_target, targets_for_action
from sc2bench_env.catalog.sources import unit_source_names
from sc2bench_env.interface.observations import training_slots


def catalog_roles(name: str, forms: Sequence[Mapping[str, Any]], race: str) -> List[str]:
    found = list(knowledge._roles(name, forms, race))
    if found != ["unknown"]:
        return found
    targets = list(get_catalog(race=race).targets)
    spec = next((item for item in targets if item.name == name), None)
    has_weapon = any(bool(item.get("weapons")) for item in forms)
    resolved: List[str] = []
    if spec is not None and spec.action == "research":
        resolved.append("tech")
    elif spec is not None and spec.action in {"build", "morph_townhall"}:
        if has_weapon:
            resolved.append("defense")
        elif "techlab" in name or name.endswith("reactor"):
            resolved.append("production")
        elif any(item.action == "train" and item.produced_at == name for item in targets):
            resolved.append("production")
        elif any(item.action == "research" and item.produced_at == name for item in targets):
            resolved.append("tech")
        else:
            resolved.append("tech")
    return resolved or ["unknown"]


def attach(payload: Dict[str, Any], race: str, name: str) -> Dict[str, Any]:
    result = knowledge.attach(payload, race, name)
    if result.get("roles") == ["unknown"]:
        result["roles"] = catalog_roles(name, knowledge._forms(race, name), race)
    return result


def names_for(race: str, kind: str) -> List[str]:
    """Canonical names a knowledge query of this kind can resolve."""
    names = []
    for spec in get_catalog(race=race).targets:
        if kind == "unit" and spec.action == "train":
            names.append(spec.name)
        elif kind == "building" and spec.action in {"build", "morph_townhall"}:
            names.append(spec.name)
        elif kind == "research" and spec.action == "research":
            names.append(spec.name)
    for entry, row in (knowledge._platform().get("observable_only") or {}).items():
        if row.get("kind") == kind and row.get("race") == race:
            names.append(entry)
    return names


def close_names(race: str, query: str, kind: str) -> List[str]:
    pool = names_for(race, kind)
    return difflib.get_close_matches(str(query or "").strip().lower(), pool, n=5, cutoff=0.5)


def observable_groups(race: str) -> Dict[str, List[str]]:
    controllable = {spec.name for spec in get_catalog(race=race).targets}
    mapping = ((knowledge._aliases().get("units") or {}).get(race) or {})
    units, buildings = [], []
    for canonical in sorted(set(mapping.values())):
        if canonical in controllable:
            continue
        row = knowledge._observable(canonical, race) or {}
        kind = row.get("kind")
        if kind is None:
            forms = knowledge._forms(race, canonical)
            kind = "building" if forms and all(item.get("is_structure") for item in forms) else "unit"
        if kind == "building":
            buildings.append(canonical)
        else:
            units.append(canonical)
    return {"units": units, "buildings": buildings}


def observable_payload(race: str, name: str, kind: str) -> Optional[Dict[str, Any]]:
    """A query hit for an observation alias that is not a production target."""
    canonical = str(name or "").strip().lower()
    forms = knowledge._forms(race, canonical)
    observed = knowledge._observable(canonical, race)
    listed = (knowledge._platform().get("observable_only") or {}).get(canonical)
    if isinstance(listed, Mapping) and listed.get("race") not in (None, "", race):
        return None
    if observed is None and not forms:
        return None
    if get_target(canonical, race=race) is not None:
        return None
    resolved_kind = (observed or {}).get("kind")
    if resolved_kind is None:
        resolved_kind = "building" if forms and all(item.get("is_structure") for item in forms) else "unit"
    if resolved_kind != kind:
        return {"name": canonical, "error": f"not_a_{kind}_target"}
    row = knowledge.primary_unit(race, canonical)
    payload: Dict[str, Any] = {
        "name": canonical,
        "minerals": "unknown" if row is None else row.get("mineral_incremental"),
        "vespene": "unknown" if row is None else row.get("vespene_incremental"),
        "time_seconds": "unknown" if row is None else row.get("build_time_seconds"),
        "prerequisites": [],
        "description": (observed or {}).get("platform_behavior") or "Observation alias. Not a direct production target.",
    }
    if kind == "unit":
        food = None if row is None else row.get("food_required")
        payload.update({
            "supply": food if food is not None else "unknown",
            "produced_at": "unknown",
        })
    elif kind == "building":
        payload.update({"builder": "unknown", "kind": "building"})
    return attach(payload, race, canonical)


from typing import Dict, List, Mapping, Optional, Sequence

from sc2bench_env.catalog.registry import get_target
from sc2bench_env.interface.races import require_supported_own_race
from sc2bench_env.interface.tools import KNOWLEDGE_TOOLS

_KNOWLEDGE_RACES = ("terran", "protoss", "zerg")

def _spec_payload(spec, *, kind: str, race: str = "terran") -> Dict[str, Any]:
    payload = {
        "name": spec.name,
        "minerals": spec.minerals,
        "vespene": spec.vespene,
        "time_seconds": spec.base_time_seconds,
        "prerequisites": list(spec.prerequisites),
        "description": spec.description,
    }
    if spec.action == "morph_townhall":
        payload["action"] = "morph_townhall"
    if spec.mechanism:
        payload["mechanism"] = spec.mechanism
    if spec.production_batch_size != 1:
        payload["production_batch_size"] = spec.production_batch_size
    if kind == "unit":
        payload.update({
            "supply": spec.supply,
            "produced_at": spec.produced_at,
            "dispatchable": spec.dispatchable,
        })
        sources = unit_source_names(spec, race=race)
        if len(sources) > 1:
            payload["source_options"] = list(sources)
            payload["source_count"] = 2 if spec.mechanism == "merge" else 1
        if spec.mechanism in {"queue", "warp"} and spec.produced_at:
            producers = prerequisite_keys(spec.produced_at, race=race)
            if len(producers) > 1:
                payload["producer_options"] = list(producers)
    elif kind == "building":
        worker = {"protoss": "probe", "zerg": "drone"}.get(race, "scv")
        payload.update({"builder": spec.produced_at or spec.morph_from or worker, "kind": spec.kind})
    elif kind == "research":
        payload.update({"facility": spec.produced_at})
    return payload


def _knowledge_name(name, race, actions=()):
    """Accept formatting differences only in lookups. Keep ambiguous names distinct."""
    key = "_".join(str(name).lower().replace("_", " ").split())
    exact = get_target(key, race=race)
    if exact and (not actions or exact.action in actions):
        return key
    compact = key.replace("_", "")
    matches = [item.name for item in get_catalog(race=race).targets
               if (not actions or item.action in actions) and item.name.replace("_", "") == compact]
    return matches[0] if len(matches) == 1 else key


def _lookup(name: str, *, race: str, expected_actions: Sequence[str], kind: str) -> Dict[str, Any]:
    key = _knowledge_name(name, race, expected_actions)
    spec = get_target(key, race=race)
    if spec is None:
        observed = observable_payload(race, key, kind)
        if observed is not None:
            return observed
        return {
            "name": name,
            "error": "unknown_target",
            "candidates": close_names(race, name, kind),
        }
    if spec.action not in expected_actions:
        return {"name": spec.name, "error": f"not_a_{kind}_target", "action": spec.action}
    payload = _spec_payload(spec, kind=kind, race=race)
    if spec.production_batch_size > 1:
        payload["minerals_per_order"] = spec.minerals * spec.production_batch_size
        payload["gas_per_order"] = spec.vespene * spec.production_batch_size
    if spec.morph_from:
        payload["morph_from"] = spec.morph_from
    if kind == "research":
        payload["availability"] = (
            "controllable" if knowledge.upgrade_row(race, spec.name) is not None else "unavailable"
        )
        return payload
    payload = attach(payload, race, spec.name)
    if kind == "unit" and spec.mechanism == "unit_morph" and payload.get("food_provided"):
        # The completed form replaces the source's contribution to the cap.
        payload["supply_cap_change"] = payload["food_provided"] - knowledge.food_provided(race, spec.produced_at)
    # The executable catalog owns platform support. Observation overlays can
    # retain historical entries for units later exposed through production.
    payload["availability"] = "controllable" if spec.executable else "knowledge_only"
    return payload


def query_unit_data(names: Sequence[str], *, race: str = "terran") -> Dict[str, Any]:
    return {"results": [_lookup(name, race=race, expected_actions=("train",), kind="unit") for name in names]}


def query_building_data(names: Sequence[str], *, race: str = "terran") -> Dict[str, Any]:
    rows = [
        _lookup(name, race=race, expected_actions=("build", "morph_townhall"), kind="building")
        for name in names
    ]
    # Reverse only explicit tech dependencies. A producer (e.g. a Hatchery
    # for larva) need not itself be a prerequisite for the target.
    for action, category in (("train", "units"), ("research", "research")):
        targets = targets_for_action(action, race=race)
        for row in rows:
            if row.get("availability") != "controllable":
                continue
            building = row["name"]
            implied = {building}
            if row["kind"] == "addon":
                implied.add(row["builder"])
            unlocks = {
                spec.name: [req for req in spec.prerequisites if req not in implied]
                for spec in targets if building in spec.prerequisites
            }
            if unlocks:
                row.setdefault("unlocks", {})[category] = unlocks
    return {"results": rows}


def query_research_data(names: Sequence[str], *, race: str = "terran") -> Dict[str, Any]:
    return {
        "results": [_lookup(name, race=race, expected_actions=("research",), kind="research") for name in names]
    }


def _step_status(item, observation, *, race, exact):
    """Describe owned assets at decision start, independently of the static graph."""
    if item is None:
        return "unknown"
    name = item.name
    if item.action == "research":
        research = observation.get("research")
        if not isinstance(research, Mapping):
            return "unknown"
        return str(research.get(name, "missing")).replace("_", " ")
    if item.action == "train":
        units = observation.get("units")
        forces = observation.get("own_forces") or {}
        if isinstance(units, Mapping):
            count = units.get(name, 0)
        elif forces:
            count = sum((forces.get(key) or {}).get(name, 0) for key in ("workers", "army", "support"))
        else:
            count = "unknown"
        parts = [f"living {count}"]
        training = (observation.get("training") or {}).get(name) or {}
        for key, label in (("in_production", "training"), ("waiting_to_produce", "queued")):
            if training.get(key):
                parts.append(f"{label} {training[key]}")
        return ", ".join(parts)

    buildings = observation.get("building")
    forms = (name,) if exact else prerequisite_keys(name, race=race)
    structures = {row.get("type") for row in observation.get("structures") or () if isinstance(row, Mapping)}
    for form in forms:
        row = (buildings or {}).get(form) or {}
        if row.get("completed") or form in structures:
            return "ready" if form == name else f"ready via {form}"
    for form in forms:
        row = (buildings or {}).get(form) or {}
        for key, label in (("under_construction", "under construction"),
                           ("worker_en_route", "worker en route"), ("waiting_to_start", "queued")):
            if row.get(key):
                return label if form == name else f"{form} {label}"
    if any((row.get("to") or row.get("target")) in forms
           for row in observation.get("production_priority") or () if isinstance(row, Mapping)):
        return "queued"
    return "missing" if isinstance(buildings, Mapping) else "unknown"


def query_prerequisite_path(target: str, *, race: str = "terran",
                            observation: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:

    spec = get_target(_knowledge_name(target, race), race=race)
    if spec is None:
        return {
            "target": target,
            "error": "unknown_target",
            "candidates": list(dict.fromkeys(
                close_names(race, target, "unit")
                + close_names(race, target, "building")
                + close_names(race, target, "research")
            )),
        }
    if spec.action == "research" and knowledge.upgrade_row(race, spec.name) is None:
        return {"target": spec.name, "error": "unavailable"}
    catalog = {item.name: get_target(item.name, race=race) for item in get_catalog(race=race).targets}
    ordered: List[str] = []
    seen: set[str] = set()

    def walk(name: str) -> None:
        if name in seen:
            return
        seen.add(name)
        item = catalog.get(name)
        if item is None:
            ordered.append(name)
            return
        for req in item.prerequisites:
            walk(req)
        if name not in ordered:
            ordered.append(name)

    walk(spec.name)
    steps = []
    for index, name in enumerate(ordered, start=1):
        item = catalog.get(name)
        steps.append({
            "step": index,
            "type": None if item is None else item.action,
            "target": name,
            "minerals": None if item is None else item.minerals,
            "gas": None if item is None else item.vespene,
            "time_seconds": None if item is None else item.base_time_seconds,
            "requires": [] if item is None else list(item.prerequisites),
        })
        if item is not None and item.production_batch_size > 1:
            steps[-1].update(
                units_per_order=item.production_batch_size,
                minerals=item.minerals * item.production_batch_size,
                gas=item.vespene * item.production_batch_size,
            )
    result = {
        "target": spec.name,
        "static_dependency_path": True,
        "note": "Static dependency path, not a match build order.",
        "path": ordered,
        "steps": steps,
    }
    if observation:
        for step in steps:
            name = step["target"]
            step["status"] = _step_status(
                catalog.get(name), observation, race=race,
                exact=name == spec.name or name == spec.morph_from,
            )
        _with_snapshot_time(result, observation)
    return result


def _require_knowledge_race(race: Any) -> str:
    if race not in _KNOWLEDGE_RACES:
        raise ValueError("race must be terran, protoss or zerg")
    return str(race)


def query_race_data(race: str) -> Dict[str, Any]:
    from sc2bench_env.catalog.presentation import ordered_target_names
    from sc2bench_env.runtime.query_tools import observable_groups

    require_supported_own_race(race)
    catalog = get_catalog(race=race)
    units, buildings, research, structure = [], [], [], []
    for spec in catalog.targets:
        if not spec.executable:
            continue
        if spec.action == "train":
            units.append(spec.name)
        elif spec.action == "build":
            buildings.append(spec.name)
        elif spec.action == "research" and knowledge.upgrade_row(race, spec.name) is not None:
            research.append(spec.name)
        elif spec.action == "morph_townhall":
            structure.append(spec.name)
    return {
        "race": race,
        "units": ordered_target_names(units, race=race, action="train"),
        "buildings": ordered_target_names(buildings, race=race, action="build"),
        "research": ordered_target_names(research, race=race, action="research"),
        "morph_townhall": ordered_target_names(structure, race=race, action="morph_townhall"),
        "observable_only": observable_groups(race),
        "platform_abilities": [
            spec.name for spec in catalog.targets
            if spec.action in {"scan", "call_mule", "supply_drop", "chrono_boost", "inject_larva", "spawn_creep_tumor", "scout"}
        ],
    }


def query_map_overview(observation: Mapping[str, Any]) -> Dict[str, Any]:
    topology = dict(observation.get("map_topology") or {})
    return {"map_topology": topology}


def query_zone_state(
    observation: Mapping[str, Any], zone_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    all_rows = [
        row for row in observation.get("zone_state") or []
        if isinstance(row, Mapping)
    ]
    wanted = (
        [str(row.get("zone_id")) for row in all_rows if row.get("zone_id") is not None]
        if zone_ids is None
        else [str(zone) for zone in zone_ids]
    )
    wanted_set = set(wanted)
    rows = [
        row for row in all_rows if row.get("zone_id") in wanted_set
    ]
    resources = [
        row for row in (observation.get("map_control") or {}).get("base_resources") or []
        if isinstance(row, Mapping) and row.get("zone_id") in wanted_set
    ]
    missing = [zone for zone in wanted if zone not in {row.get("zone_id") for row in rows}]
    return {"zones": rows, "base_resources": resources, "unknown_zone_ids": missing}


def query_route(observation: Mapping[str, Any], from_zone: str, to_zone: str) -> Dict[str, Any]:
    topology = observation.get("map_topology") or {}
    rows = {row.get("zone_id"): row for row in topology.get("zones") or [] if isinstance(row, Mapping)}
    if from_zone not in rows or to_zone not in rows:
        return {"from_zone": from_zone, "to_zone": to_zone, "error": "unknown_zone"}
    if from_zone == to_zone:
        return {"from_zone": from_zone, "to_zone": to_zone, "path": [from_zone], "segments": [], "total_distance": 0}
    neighbors = {
        name: [item["zone_id"] for item in (row.get("corridor_neighbors") or []) if isinstance(item, Mapping)]
        for name, row in rows.items()
    }
    distances = {}
    for name, row in rows.items():
        for item in row.get("corridor_neighbors") or []:
            if isinstance(item, Mapping):
                distances[(name, item["zone_id"])] = item.get("path_distance")
    best = {from_zone: 0.0}
    queue = [(0.0, from_zone, [from_zone])]
    while queue:
        total, current, path = heapq.heappop(queue)
        if total != best.get(current):
            continue
        if current == to_zone:
            segments = [
                {"from": path[i], "to": path[i + 1],
                 "distance": distances.get((path[i], path[i + 1]))}
                for i in range(len(path) - 1)
            ]
            return {
                "from_zone": from_zone, "to_zone": to_zone, "path": path,
                "segments": segments, "total_distance": total,
                "distance_meaning": "shortest_known_path",
            }
        for neighbor in neighbors.get(current, []):
            step = distances.get((current, neighbor))
            if not isinstance(step, (int, float)):
                continue
            nxt = total + float(step)
            if nxt < best.get(neighbor, float("inf")):
                best[neighbor] = nxt
                heapq.heappush(queue, (nxt, neighbor, path + [neighbor]))
    return {"from_zone": from_zone, "to_zone": to_zone, "error": "no_corridor_path"}


def _training_capacity(spec, rows, observation, *, race, larva):
    """Compatible slots or source units, before resource, supply and tech checks."""
    if spec.mechanism == "larva":
        yield dict(target=spec.name, facility="larva", available=larva,
                   batch_size=spec.production_batch_size)
        return
    if spec.mechanism == "merge":
        free = (observation.get("own_forces") or {}).get("free")
        sources = unit_source_names(spec, race=race)
        pairs = sum(free.get(name, 0) for name in sources) // 2 if isinstance(free, Mapping) else None
        yield dict(target=spec.name, facility="templar pairs", available=pairs)
        return
    if spec.mechanism == "unit_morph":
        row = rows.get(spec.name + "_source", {})
        yield dict(target=spec.name, facility=spec.produced_at,
                   available=row.get("source_available", row.get("free_slots")))
        return
    # Town halls share one row, but Gateways and Warp Gates have separate queues.
    producers = (spec.produced_at, "warpgate") if spec.mechanism == "warp" else (spec.produced_at,)
    for name in producers:
        row = rows.get(name, {})
        free, total = row.get("free_slots"), row.get("capacity")
        if f"{name}_techlab" in spec.prerequisites:
            free, total = row.get("free_techlab_slots"), row.get("techlab_hosts")
            name += " + Tech Lab"
        elif name == "warpgate":
            free = row.get("ready_to_warp", free)
        yield dict(target=spec.name, facility=name, free_slots=free, capacity=total)


def production_stockpile(observation):
    """Actual decision-start values, before any projected queue spending."""
    economy = observation.get("economy") or {}
    return {key: economy[key] for key in ("minerals", "vespene", "supply_left") if key in economy}


def query_production_state(
    observation: Mapping[str, Any],
    *,
    actions: Sequence[str] = (),
    targets: Sequence[str] = (),
    race: str = "terran",
) -> Dict[str, Any]:
    """Return current production detail from the frozen Observation."""
    action_filter = {str(item) for item in actions}
    target_filter = {str(item) for item in targets}
    known_targets = {spec.name for spec in get_catalog(race=race).targets}
    known_targets.update(str(row.get("id")) for row in observation.get("structures") or []
                         if isinstance(row, Mapping) and row.get("id"))
    known_targets.update(str(row.get("target")) for row in observation.get("production_priority") or []
                         if isinstance(row, Mapping) and row.get("target"))
    specs = []
    # Include direct dependencies, without pulling the entire tech tree into a queue query.
    work_targets = set(target_filter)
    for name in sorted(target_filter & known_targets):
        spec = get_target(name, race=race)
        if spec is None:
            continue
        specs.append(spec)
        for req in spec.prerequisites:
            work_targets.update((req,) if req == spec.morph_from else prerequisite_keys(req, race=race))
        if spec.mechanism == "larva":
            work_targets.update(prerequisite_keys(spec.produced_at, race=race))
        elif spec.produced_at or spec.morph_from:
            work_targets.add(spec.produced_at or spec.morph_from)
        work_targets.update(unit_source_names(spec, race=race))

    def wanted(action: str, target: str) -> bool:
        return (not action_filter or action in action_filter) and (
            not target_filter or target in work_targets
        )

    matches = [
        (position, dict(row)) for position, row in enumerate(observation.get("production_priority") or [], 1)
        if isinstance(row, Mapping)
        and (wanted(str(row.get("action") or ""), str(row.get("target") or ""))
             or str(row.get("to") or "") in work_targets
             and (not action_filter or row.get("action") in action_filter))
    ]
    priority = [row for _, row in matches]
    detail_targets = set(target_filter)
    detail_targets.update(str(row["to"]) for row in priority
                          if row.get("target") in target_filter and row.get("to"))
    detail_targets.update(str(row["type"]) for row in observation.get("structures") or []
                          if isinstance(row, Mapping) and row.get("id") in target_filter and row.get("type"))
    related_facilities = set(detail_targets)
    if target_filter:
        pending = list(detail_targets)
        visited = set()
        while pending:
            target = pending.pop()
            if target in visited:
                continue
            visited.add(target)
            for equivalent in prerequisite_keys(target, race=race):
                if equivalent not in related_facilities:
                    related_facilities.add(equivalent)
                    pending.append(equivalent)
            spec = get_target(target, race=race)
            if spec is not None and spec.mechanism == "larva":
                # The town hall queue trains Queens. Its slots do not produce larvae.
                related_facilities.add("larva")
                continue
            producer = (spec.produced_at or spec.morph_from) if spec is not None else ""
            if producer:
                related_facilities.add(producer)
                producer_spec = get_target(producer, race=race)
                if producer_spec is not None and producer_spec.kind != "unit":
                    pending.append(producer)
            if spec is not None and spec.mechanism in {"unit_morph", "merge"}:
                related_facilities.add(target + "_source")
    larva_available = None
    for row in observation.get("production") or []:
        if not isinstance(row, Mapping):
            continue
        if row.get("resource") == "larva" and row.get("available") is not None:
            larva_available = row.get("available")
            break
        if row.get("facility") == "larva":
            larva_available = row.get("available", row.get("free_slots", row.get("ready_grounded")))
            break
        if row.get("larva") is not None:
            larva_available = row.get("larva")
            break
    buildings = observation.get("building")
    infrastructure = {
        str(name): dict(row) if isinstance(row, Mapping) else row
        for name, row in buildings.items()
        if not target_filter or str(name) in related_facilities or str(name) in work_targets
    } if isinstance(buildings, Mapping) else {}
    capacity = observation.get("production")
    hidden_capacity = {"occupied_slots", "queue_capacity", "queued_orders", "free_queue_positions"}
    capacity = ([{key: value for key, value in row.items() if key not in hidden_capacity}
                 for row in capacity if isinstance(row, Mapping)
                 and (not target_filter or str(row.get("facility")) in related_facilities)]
                if isinstance(capacity, (list, tuple)) else None)
    for row in capacity or ():
        if row.get("reserved_for_morph"):
            row["free_slots"], row["capacity"] = training_slots(row)
    training = observation.get("training")
    research = observation.get("research")
    work_targets.update(detail_targets)

    def construction_wanted(name):
        spec = get_target(name, race=race)
        action = "morph_townhall" if spec is not None and spec.action == "morph_townhall" else "build"
        return wanted(action, name)
    observed_work = {
        "construction": {name: row["under_construction"] for name, row in buildings.items()
                         if isinstance(row, Mapping) and type(row.get("under_construction")) is int
                         and row["under_construction"] > 0 and construction_wanted(name)}
                         if isinstance(buildings, Mapping) else None,
        "training": {name: row["in_production"] for name, row in training.items()
                     if isinstance(row, Mapping) and type(row.get("in_production")) is int
                     and row["in_production"] > 0 and wanted("train", name)}
                     if isinstance(training, Mapping) else None,
        "research": [name for name, state in research.items()
                     if state == "in_progress" and wanted("research", name)]
                     if isinstance(research, Mapping) else None,
    }
    result = {
        "filters": {"actions": sorted(action_filter), "targets": sorted(target_filter)},
        "persistent_work": priority,
        "infrastructure": infrastructure,
        "production_capacity": capacity,
        "observed_work": observed_work,
        "larva_available": larva_available if not target_filter or "larva" in related_facilities else None,
    }
    if any(row.get("shortfall") for row in priority):
        result["stockpile"] = production_stockpile(observation)
    if action_filter or target_filter:
        result["queue_positions"] = [position for position, _ in matches]
    rows = {row.get("facility"): row for row in capacity or ()}
    compatible = [entry for spec in specs if spec.action == "train"
                  and (not action_filter or "train" in action_filter)
                  for entry in _training_capacity(spec, rows, observation, race=race, larva=larva_available)]
    if compatible:
        result["target_capacity"] = compatible
    unknown = sorted(target_filter - known_targets)
    if unknown:
        result["unknown_targets"] = unknown
    return result


def query_army_state(
    observation: Mapping[str, Any], *, groups: Sequence[str] = (),
) -> Dict[str, Any]:
    """Return group detail and ownership counts from the frozen Observation."""
    wanted = [str(item) for item in groups]
    all_groups = observation.get("combat")
    groups_known = isinstance(all_groups, Mapping)
    if not groups_known:
        all_groups = {}
    selected = {}
    for name, row in all_groups.items():
        if wanted and str(name) not in set(wanted):
            continue
        if isinstance(row, Mapping):
            public_row = dict(row)
            # Unit tags and backend micro counters are diagnostic identities,
            # not part of the high-level group-control contract.
            public_row.pop("member_tags", None)
            public_row.pop("skill_evidence", None)
            selected[str(name)] = public_row
        else:
            selected[str(name)] = row
    missing = [name for name in wanted if name not in all_groups] if groups_known else []
    return {
        "own_forces": dict(observation.get("own_forces") or {}),
        "groups": selected if groups_known else None,
        "outbound_group_count": sum(name != "group_0" for name in all_groups) if groups_known else None,
        "unknown_groups": missing,
    }


def _with_snapshot_time(payload: Dict[str, Any], observation: Mapping[str, Any]) -> Dict[str, Any]:
    game = observation.get("game") or {}
    if isinstance(game, Mapping):
        payload.setdefault("as_of_game_time", game.get("game_time_seconds"))
    return payload


def run_query(
    name: str,
    arguments: Optional[Mapping[str, Any]] = None,
    *,
    observation: Optional[Mapping[str, Any]] = None,
    race: str = "terran",
) -> Dict[str, Any]:
    arguments = dict(arguments or {})
    observation = observation or {}
    try:
        if name == "query_map_overview":
            return _with_snapshot_time(query_map_overview(observation), observation)
        if name == "query_zone_state":
            ids = arguments.get("zone_ids")
            if ids is not None and not isinstance(ids, list):
                return {"error": "zone_ids must be an array of strings"}
            return _with_snapshot_time(query_zone_state(observation, ids), observation)
        if name == "query_route":
            return _with_snapshot_time(query_route(observation, str(arguments.get("from_zone") or ""), str(arguments.get("to_zone") or "")), observation)
        if name == "query_production_state":
            return _with_snapshot_time(query_production_state(
                observation,
                actions=list(arguments.get("actions") or []),
                targets=list(arguments.get("targets") or []),
                race=race,
            ), observation)
        if name == "query_army_state":
            return _with_snapshot_time(query_army_state(
                observation, groups=list(arguments.get("groups") or []),
            ), observation)
        if name in KNOWLEDGE_TOOLS:
            selected = _require_knowledge_race(arguments.get("race"))
            if name == "query_unit_data":
                return query_unit_data(list(arguments.get("names") or []), race=selected)
            if name == "query_building_data":
                return query_building_data(list(arguments.get("names") or []), race=selected)
            if name == "query_research_data":
                return query_research_data(list(arguments.get("names") or []), race=selected)
            if name == "query_prerequisite_path":
                own_race = (observation.get("game") or {}).get("race") or race
                return query_prerequisite_path(str(arguments.get("target") or ""), race=selected,
                                               observation=observation if selected == own_race else None)
            return query_race_data(selected)
    except ValueError as exc:
        return {"error": str(exc)}
    return {"error": f"unknown_tool {name}"}
