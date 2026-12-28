"""Snapshot and demands to a structured Observation."""

from __future__ import annotations

from collections import Counter

from sc2bench_env.interface.feedback import CAST_ACTIONS
from sc2bench_env.interface.observations import (
    LONG_PRODUCTION_QUEUE, EconomyView, GameView, MapControlView, Observation, ResourcesView,
    split_own_forces,
)

def build_observation(snapshot, task_manager, config, previous=None) -> Observation:
    assert config is not None
    under = dict(snapshot.info.get("under_construction") or {})
    in_prod = dict(snapshot.info.get("in_production_units") or {})
    in_research = snapshot.info.get("in_progress_research") or []
    if isinstance(in_research, dict):
        in_research = [key for key, value in in_research.items() if value]
    else:
        in_research = list(in_research)
    upgrades = list(snapshot.info.get("upgrades") or [])
    building = task_manager.building_summary(snapshot.buildings, under)
    training = task_manager.training_summary(in_prod)
    research = task_manager.research_summary(upgrades, in_research)
    active = task_manager.active_demands()
    scout_demand = next(
        (d for d in active if d.action == "scout"),
        None,
    )
    race_view = build_race_view(
        race=config.race, snapshot=snapshot, scout_demand=scout_demand,
    )
    pending_casts = Counter(d.action for d in active if d.action in CAST_ACTIONS)
    if pending_casts:
        race_view.abilities["pending_casts"] = dict(pending_casts)
    combat = combat_summary(snapshot, task_manager)
    limit = config.game_time_limit_seconds
    remaining = None
    if limit is not None:
        remaining = max(0.0, float(limit) - float(snapshot.game_time_seconds))
    # Count living permanent workers from the same entity inventory as
    # Own Forces, including loaded workers. Food-workers is not inventory.
    worker_count = sum(int(snapshot.units.get(name, 0)) for name in ("scv", "probe", "drone"))
    army_supply = int(
        snapshot.info.get(
            "supply_army",
            max(0, int(snapshot.supply_used) - worker_count),
        )
    )
    own_base_count = int(snapshot.info.get("base_count", sum(
        row.get("known_owner") == "self"
        for row in snapshot.info.get("zone_state") or []
    )))
    zones = list(snapshot.info.get("zones") or [])
    zone_state = list(snapshot.info.get("zone_state") or [])
    known_enemy = int(snapshot.info.get("known_enemy_base_count", 0))
    map_own_base_count = int(snapshot.info.get("own_base_count", own_base_count))
    unconfirmed = int(
        snapshot.info.get(
            "unconfirmed_expansion_count",
            max(0, len(zones) - map_own_base_count - known_enemy),
        )
    )
    observed_race = snapshot.info.get("identified_enemy_race")
    enemy_race = (observed_race if observed_race in {"terran", "protoss", "zerg"}
                  else "unknown" if config.enemy_race == "random" else config.enemy_race)
    resources = ResourcesView(
        minerals=snapshot.minerals,
        vespene=snapshot.vespene,
        supply_used=snapshot.supply_used,
        supply_cap=snapshot.supply_cap,
    )
    topology = dict(snapshot.info.get("map_topology") or {})
    relevant = relevant_zone_ids(
        {"zone_state": zone_state, "map_topology": topology, "combat": combat,
         "scouting": race_view.scouting},
        previous,
    )
    targets = available_targets(
        race=config.race, building=building,
        structures=list(snapshot.info.get("structures") or []),
        research=research,
        units=dict(snapshot.units),
        worker_count=snapshot.info.get("supply_workers"),
        production=snapshot.info.get("production"),
    )
    return Observation(
        game_time_seconds=snapshot.game_time_seconds,
        race=config.race,
        enemy_race=enemy_race,
        resources=resources,
        game=GameView(
            game_time_seconds=float(snapshot.game_time_seconds),
            game_time_limit_seconds=limit,
            seconds_remaining=remaining,
            race=config.race,
            enemy_race=enemy_race,
            status="terminated" if snapshot.terminated else "ongoing",
            result=snapshot.result,
            end_reason=snapshot.end_reason,
        ),
        economy=EconomyView(
            minerals=snapshot.minerals,
            vespene=snapshot.vespene,
            supply_used=snapshot.supply_used,
            supply_cap=snapshot.supply_cap,
            supply_left=max(0, int(snapshot.supply_cap) - int(snapshot.supply_used)),
            worker_count=worker_count,
            workers_on_minerals=snapshot.info.get("workers_on_minerals"),
            mineral_worker_saturation=snapshot.info.get("mineral_worker_saturation"),
            workers_on_vespene=snapshot.info.get("workers_on_vespene"),
            vespene_worker_saturation=snapshot.info.get("vespene_worker_saturation"),
            workers_other=snapshot.info.get("workers_other"),
            worker_assignment_limits=snapshot.info.get("worker_assignment_limits", []),
            army_supply=army_supply,
            mineral_income_per_minute=snapshot.info.get("mineral_income_per_minute"),
            vespene_income_per_minute=snapshot.info.get("vespene_income_per_minute"),
            bases_ready=snapshot.info.get("bases_ready"),
            bases_building=snapshot.info.get("bases_building"),
            gas_sites_operational=snapshot.info.get("gas_sites_operational"),
            gas_sites_building=snapshot.info.get("gas_sites_building"),
            gas_sites_buildable=snapshot.info.get("gas_sites_buildable"),
        ),
        map_control=MapControlView(
            own_base_count=map_own_base_count,
            known_enemy_base_count=known_enemy,
            unconfirmed_expansion_count=unconfirmed,
            base_resources=list(snapshot.info.get("base_resources") or []),
        ),
        zone_state=zone_state,
        map_topology=topology,
        production_priority=task_manager.production_priority_summary(),
        production=snapshot.info.get("production"),
        own_forces=own_forces_view(snapshot, task_manager, combat=combat),
        abilities=race_view.abilities,
        units=dict(snapshot.units),
        buildings=dict(snapshot.buildings),
        building=building,
        training=training,
        research=research,
        combat=combat,
        scouting=race_view.scouting,
        upgrades=upgrades,
        structures=list(snapshot.info.get("structures") or []),
        base_count=own_base_count,
        zones=zones,
        **race_view.legacy_attributes,
        recent_events=list(task_manager.recent_events[-8:]),
        available_targets=targets,
        relevant_zone_ids=relevant,
        terminated=snapshot.terminated,
    )

def morph_source_reservations(task_manager, available) -> dict[str, int]:
    """Source units held by an unfinished unit morph or merge.

    In-flight morphs have already left the source count, so only units still
    waiting to start are held back from a new combat order.
    """
    from sc2bench_env.runtime.task import pending_morph_source_counts
    return pending_morph_source_counts(task_manager.active_demands(), available,
                                      race=getattr(task_manager, "race", None))


def assigned_army_counts(snapshot, task_manager, *, combat=None, include_morph_reservations=True) -> dict[str, int]:
    bound: dict[str, int] = {}
    if combat is not None:
        for label, row in combat.items():
            if label == "group_0" or not isinstance(row, dict):
                continue
            for name, count in dict(row.get("alive") or {}).items():
                bound[str(name)] = bound.get(str(name), 0) + int(count)
    else:
        progress = dict(snapshot.info.get("combat_progress") or {})
        for demand in task_manager.active_demands():
            if demand.action != "combat":
                continue
            row = progress.get(demand.demand_id) or {}
            alive = row.get("alive")
            units = alive if isinstance(alive, dict) else (demand.units or {})
            for name, count in units.items():
                bound[str(name)] = bound.get(str(name), 0) + int(count)
    for name, count in dict(snapshot.info.get("unavailable_army") or {}).items():
        if not include_morph_reservations:
            count = max(0, int(count) - int((snapshot.info.get("releasable_morph_sources") or {}).get(name, 0)))
        bound[str(name)] = max(bound.get(str(name), 0), int(count))
    available = {name: max(0, int(count) - bound.get(name, 0))
                 for name, count in snapshot.units.items()}
    if include_morph_reservations:
        for name, count in morph_source_reservations(task_manager, available).items():
            bound[name] = bound.get(name, 0) + count
    return bound

def own_forces_view(snapshot, task_manager, *, combat=None):
    forces = split_own_forces(
        snapshot.units,
        assigned=assigned_army_counts(snapshot, task_manager, combat=combat),
        bunker_garrison=snapshot.info.get("bunker_garrison"),
        race=getattr(task_manager, "race", None),
    )
    forces.losses = dict(snapshot.info.get("army_losses") or {})
    forces.losses_by_zone = {z: dict(row) for z, row in (snapshot.info.get("losses_by_zone") or {}).items()}
    forces.home_defense = {name: count for name, count in snapshot.info.get("home_defense", {}).items()
                           if name in forces.assigned}
    forces.outside_pool = {name: count for name, count in snapshot.info.get("outside_pool", {}).items()
                           if name in forces.assigned and count > 0}
    forces.mule_arrivals = dict(snapshot.info.get("mule_arrivals") or {})
    return forces

def idle_army_counts(snapshot, task_manager, *, combat=None, include_morph_reservations=True) -> dict[str, int]:
    army = dict(split_own_forces(
        snapshot.units, race=getattr(task_manager, "race", None),
    ).army)
    bound = assigned_army_counts(snapshot, task_manager, combat=combat,
                                include_morph_reservations=include_morph_reservations)
    return {
        name: max(0, int(army.get(name, 0)) - int(bound.get(name, 0)))
        for name in set(army) | set(bound)
    }


def _clamp_group_alive_to_inventory(
    snapshot, summary: dict[str, dict], *, race: str | None,
) -> None:
    """Keep all group rows within the current same-frame unit inventory."""
    remaining = dict(split_own_forces(snapshot.units, race=race).army)
    for row in summary.values():
        alive = row.get("alive") if isinstance(row, dict) else None
        if not isinstance(alive, dict):
            continue
        reconciled: dict[str, int] = {}
        for name, raw_count in alive.items():
            count = max(0, int(raw_count))
            available = max(0, int(remaining.get(str(name), 0)))
            kept = min(count, available)
            if kept:
                reconciled[str(name)] = kept
            remaining[str(name)] = available - kept
        row["alive"] = reconciled

def combat_summary(snapshot, task_manager) -> dict[str, dict]:
    progress = dict(snapshot.info.get("combat_progress") or {})
    summary: dict[str, dict] = {}
    for demand in task_manager.active_demands():
        if demand.action != "combat":
            continue
        label = demand.group or "unassigned_group"
        row = progress.get(demand.demand_id) or {}
        alive = row.get("alive")
        if not isinstance(alive, dict):
            alive = dict(demand.units or {})
        current_style = row.get("style") or demand.style
        summary[label] = {
            "status": "active",
            "style": current_style,
            "target": row.get("target") if current_style == "clear" else demand.target,
            "requested": dict(demand.units or {}),
            "alive": {str(k): int(v) for k, v in alive.items()},
            "assigned": bool(row.get("assigned", True)),
            "nearest_zone": row.get("nearest_zone"),
        }
        order_started_at = getattr(
            demand, "order_started_at", getattr(demand, "created_at", None),
        )
        if isinstance(order_started_at, (int, float)):
            summary[label]["order_seconds"] = max(
                0, int(float(snapshot.game_time_seconds) - float(order_started_at))
            )
        reinforcement_history = getattr(demand, "reinforcement_history", ())
        if reinforcement_history:
            summary[label]["reinforcements"] = [
                dict(item) for item in reinforcement_history
            ]
        transfer_requests = getattr(demand, "transfer_requests", ())
        if transfer_requests:
            summary[label]["pending_transfers"] = [
                {
                    "source": item.get("source_group"),
                    "units": dict(item.get("units") or {}),
                }
                for item in transfer_requests
            ]
        merged_from = getattr(demand, "merged_from", ())
        if merged_from:
            summary[label]["merged_from"] = list(merged_from)
        merge_pending_into = getattr(demand, "merge_pending_into", None)
        if merge_pending_into:
            summary[label]["merge_pending_into"] = merge_pending_into
        merge_source_ids = getattr(demand, "merge_source_ids", ())
        if merge_source_ids:
            groups_by_id = {
                item.demand_id: item.group
                for item in task_manager.active_demands()
                if item.action == "combat" and item.group
            }
            summary[label]["pending_merge_sources"] = [
                groups_by_id.get(item, item) for item in merge_source_ids
            ]
        # The backend changes a completed attack to defend so survivors hold
        # the cleared objective. Preserve the submitted order alongside the
        # current style so this does not look like an original defend order.
        holding_after_attack = demand.style == "attack" and current_style == "defend"
        if holding_after_attack:
            summary[label]["order_transition"] = {
                "from": "attack",
                "to": "defend",
                "reason": "target_confirmed_clear",
                "automatic": True,
            }
            summary[label]["attack_result"] = "target_confirmed_clear"
            holding_since = row.get("holding_since_game_time")
            if isinstance(holding_since, (int, float)):
                summary[label]["holding_seconds"] = max(
                    0, int(float(snapshot.game_time_seconds) - float(holding_since))
                )
        if row.get("phase"):
            summary[label]["phase"] = "executing" if row["phase"] == "fight" else str(row["phase"])
            if holding_after_attack and summary[label]["phase"] == "executing":
                summary[label]["phase"] = "holding_after_attack"
        summary[label]["visible_enemy_nearby"] = row.get("visible_enemy_nearby")
        for key in ("below_half_health", "target_in_range", "only_defenders_in_range"):
            if row.get(key):
                summary[label][key] = row[key]
        for key in ("members_by_zone", "regrouping", "battlecruiser_recovery", "weapon_cooldowns"):
            if row.get(key):
                summary[label][key] = dict(row[key])
        summary[label]["weapon_cooldown_active_count"] = row.get("weapon_cooldown_active_count")
        if "cloaked" in row:
            summary[label]["cloaked"] = dict(row["cloaked"])
        if row.get("forms"):
            summary[label]["forms"] = dict(row["forms"])
        if getattr(demand, "withdrawing", False) and getattr(demand, "retreat_method", None) == "zone":
            summary[label]["withdraw_target"] = demand.target
        if row.get("auto_defense_units"):
            summary[label]["auto_defense_units"] = dict(row["auto_defense_units"])
            if row.get("auto_defense_targets"):
                summary[label]["auto_defense_targets"] = dict(row["auto_defense_targets"])
            if row.get("contact_only_near_defenders"):
                summary[label]["contact_only_near_defenders"] = True
        if getattr(demand, "recall_status", None):
            report = row.get("recall") or {}
            if report.get("command_revision") != demand.command_revision:
                report = {}
            status = report.get("status", demand.recall_status)
            recall = {"status": status}
            if report.get("waiting_for"):
                recall["waiting_for"] = report["waiting_for"]
            if status == "failed":
                recall["failure"] = report.get("failure") or demand.recall_failure
            if report.get("recalled"):
                recall["arrived"] = len(report["recalled"])
            summary[label]["recall"] = recall
            if status == "pending":
                summary[label]["phase"] = "recall_pending"
            elif status == "submitted" or demand.withdrawing:
                summary[label]["phase"] = "withdrawing"
        if row.get("search") and current_style == "clear" and summary[label].get("phase") != "recall_pending":
            summary[label]["search"] = dict(row["search"])
        if row.get("skill_evidence"):
            summary[label]["skill_evidence"] = dict(row["skill_evidence"])
        if "transport" in row:
            summary[label]["transport"] = dict(row["transport"])
        if "member_tags" in row:
            summary[label]["member_tags"] = [int(tag) for tag in row["member_tags"]]
        if row.get("end_reason"):
            summary[label]["end_reason"] = str(row["end_reason"])
    _clamp_group_alive_to_inventory(
        snapshot, summary, race=getattr(task_manager, "race", None),
    )
    main_zone = next((z.get("zone_id") for z in snapshot.info.get("zone_state", [])
                      if z.get("zone_role") == "own_main"), None)
    group0_zone = snapshot.info.get("group0_zone_id") or main_zone
    summary["group_0"] = {
        "status": "active", "style": "defend", "target": group0_zone,
        "alive": {
            k: v for k, v in idle_army_counts(
                snapshot, task_manager, combat=summary,
            ).items() if v > 0
        },
        "assigned": False, "phase": "engaging" if snapshot.info.get("group0_engaged") else "guarding",
    }
    return summary

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from sc2bench_env.catalog.races import get_catalog
from sc2bench_env.interface.races import require_supported_own_race


@dataclass
class RaceObservationView:
    abilities: Dict[str, Any] = field(default_factory=dict)
    scouting: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    legacy_attributes: Dict[str, Any] = field(default_factory=dict)


def _known_int(value: Any) -> Optional[int]:
    return None if value is None else int(value)


def _scout_row(snapshot, scout_demand, worker_key: str) -> Dict[str, Dict[str, Any]]:
    scouting: Dict[str, Dict[str, Any]] = {}
    if scout_demand is None:
        return scouting
    info = snapshot.info
    row: Dict[str, Any] = {
        'status': scout_demand.state.value,
        'route': list(scout_demand.route or ()) if scout_demand.route != 'all' else None,
    }
    progress = dict(info.get('scout_progress') or {})
    if scout_demand.route == 'all':
        row['mode'] = 'all_expansions'
        actual_route = progress.get('route')
        row['route'] = list(actual_route) if isinstance(actual_route, (list, tuple)) else None
    moving_to = progress.get('moving_to')
    if moving_to:
        row['moving_to'] = str(moving_to)
    if 'waypoint_index' in progress:
        row['waypoint_index'] = _known_int(progress['waypoint_index'])
    if 'assigned' in progress:
        assigned = progress['assigned']
        row['assigned'] = None if assigned is None else bool(assigned)
    scouting[worker_key] = row
    return scouting


def build_terran_view(*, snapshot, scout_demand=None) -> RaceObservationView:
    info = snapshot.info
    orbital_count = _known_int(info.get('orbital_count', snapshot.buildings.get('orbital_command', 0)))
    scan_ready = _known_int(info.get('scan_ready', 0))
    mule_ready = _known_int(info.get('mule_ready', info.get('scan_ready', 0)))
    energies = info.get('orbital_energies', [])
    abilities = {
        'scan_ready': scan_ready,
        'mule_ready': mule_ready,
        'orbital_energies': None if energies is None else list(energies),
    }
    for key in ('mule_target_count', 'supply_drop_ready', 'supply_drop_targets'):
        if key in info:
            abilities[key] = _known_int(info[key])
    return RaceObservationView(
        abilities=abilities,
        scouting=_scout_row(snapshot, scout_demand, 'scv'),
        legacy_attributes={
            'orbital_count': orbital_count,
            'scan_ready': scan_ready,
            'mule_ready': mule_ready,
        },
    )


def build_protoss_view(*, snapshot, scout_demand=None) -> RaceObservationView:
    info = snapshot.info
    energies = info.get('nexus_energies', [])
    abilities = {
        'chrono_ready': _known_int(info.get('chrono_ready', 0)),
        'nexus_energies': None if energies is None else list(energies),
    }
    if 'recall_ready' in info:
        abilities['recall_ready'] = _known_int(info['recall_ready'])
    if isinstance(info.get('chrono_targets'), Mapping):
        abilities['chrono_targets'] = dict(info['chrono_targets'])
    return RaceObservationView(
        abilities=abilities,
        scouting=_scout_row(snapshot, scout_demand, 'probe'),
    )


def build_zerg_view(*, snapshot, scout_demand=None) -> RaceObservationView:
    info = snapshot.info
    energies = info.get('queen_energies', [])
    abilities = {
        'inject_ready': _known_int(info.get('inject_ready', 0)),
        'queen_energies': None if energies is None else list(energies),
    }
    for key in ('inject_targets', 'inject_queens', 'inject_pending', 'spawn_creep_tumor_ready'):
        if key in info:
            abilities[key] = _known_int(info[key])
    return RaceObservationView(
        abilities=abilities,
        scouting=_scout_row(snapshot, scout_demand, 'drone'),
    )


def build_race_view(*, race: str, snapshot, scout_demand=None) -> RaceObservationView:
    require_supported_own_race(race)
    if race == 'terran':
        return build_terran_view(snapshot=snapshot, scout_demand=scout_demand)
    if race == 'protoss':
        return build_protoss_view(snapshot=snapshot, scout_demand=scout_demand)
    if race == 'zerg':
        return build_zerg_view(snapshot=snapshot, scout_demand=scout_demand)
    raise ValueError(f'No Observation view implemented for own race {race!r}')


def _positive_counts(contents: Any) -> bool:
    if not isinstance(contents, Mapping):
        return False
    for key in ("units", "buildings"):
        items = contents.get(key) or {}
        if isinstance(items, Mapping) and any(
            isinstance(count, (int, float)) and count > 0 for count in items.values()
        ):
            return True
    return False


def _ready_count(building: Mapping[str, Any], name: str) -> int:
    row = building.get(name) or {}
    if not isinstance(row, Mapping):
        return 0
    completed = row.get("completed")
    return int(completed) if type(completed) is int and completed > 0 else 0


def _observation_units(observation: Mapping[str, Any]) -> Dict[str, int]:
    raw = observation.get("units")
    if isinstance(raw, Mapping) and raw:
        return {str(name): int(count) for name, count in raw.items() if type(count) is int and count >= 0}
    forces = observation.get("own_forces") or {}
    counts: Dict[str, int] = {}
    if not isinstance(forces, Mapping):
        return counts
    for key in ("workers", "army"):
        row = forces.get(key) or {}
        if not isinstance(row, Mapping):
            continue
        for name, count in row.items():
            if type(count) is int and count >= 0:
                counts[str(name)] = counts.get(str(name), 0) + count
    return counts


def _living_count(units: Mapping[str, Any], name: str) -> int:
    count = units.get(name, 0)
    return int(count) if type(count) is int and count > 0 else 0


def available_targets(
    *,
    race: str,
    building: Optional[Mapping[str, Any]] = None,
    structures: Optional[Sequence[Mapping[str, Any]]] = None,
    research: Optional[Mapping[str, Any]] = None,
    units: Optional[Mapping[str, Any]] = None,
    worker_count: Optional[int] = None,
    production: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, List[str]]:
    """Tech and producer availability. Finished or running research is omitted.

    Resources, supply and free slots do not hide names. A completed research
    still satisfies the next level. A morph unit is listed only while its
    source unit is alive.
    """
    require_supported_own_race(race)
    building = building or {}
    units = units or {}
    # A partial inventory can omit workers, including those inside gas structures.
    # Only an explicit zero with no living builder rules out worker construction.
    worker = {"terran": "scv", "protoss": "probe", "zerg": "drone"}[race]
    if worker_count is None:
        worker_count = units.get(worker)
    no_workers = type(worker_count) is int and worker_count == 0 and not _living_count(units, worker)
    structures = list(structures or ())
    catalog = get_catalog(race=race)
    structure_types = {str(row.get("type")) for row in structures if isinstance(row, Mapping)}
    finished, running = set(), set()
    if isinstance(research, Mapping):
        for name, status in research.items():
            text = str(status)
            if text == "completed":
                finished.add(str(name))
            elif text == "in_progress":
                running.add(str(name))

    from sc2bench_env.catalog.prerequisites import prerequisite_keys
    from sc2bench_env.catalog.sources import unit_source_names
    from sc2bench_env.catalog.registry import known_target_names

    supported_research = set(known_target_names("research", race=race))

    def ready(name: str, *, exact: bool = False) -> bool:
        keys = (name,) if exact else prerequisite_keys(name, race=race)
        return any(
            _ready_count(building, key) > 0
            or key in structure_types
            or key in finished
            or _living_count(units, key) > 0
            for key in keys
        )

    def prereqs_met(spec) -> bool:
        return all(ready(req) for req in spec.prerequisites)

    def producer_ready(spec) -> bool:
        if spec.mechanism in {"unit_morph", "merge"}:
            return any(ready(name) for name in unit_source_names(spec, race=race))
        if spec.mechanism == "larva":
            # Surviving larva can hatch after the last town hall dies. A live
            # town hall also supports requests waiting for its next larva.
            return ready(spec.produced_at) or any(
                isinstance(row, Mapping) and row.get("facility") == "larva"
                and type(row.get("ready_grounded")) is int and row["ready_grounded"] > 0
                for row in production or ())
        return ready(spec.produced_at)

    grouped: Dict[str, List[str]] = {"build": [], "train": [], "research": [], "morph_townhall": []}
    for spec in catalog.targets:
        if spec.action not in grouped or not spec.executable:
            continue
        source = spec.morph_from or (spec.produced_at if spec.mechanism == "structure_morph" else "")
        if spec.mechanism == "structure_morph" and source and not ready(source, exact=True):
            continue
        if spec.action == "build" and prereqs_met(spec):
            if no_workers and spec.kind == "building" and spec.mechanism == "construct":
                continue
            grouped["build"].append(spec.name)
        elif spec.action == "train" and prereqs_met(spec) and producer_ready(spec):
            grouped["train"].append(spec.name)
        elif (
            spec.action == "research"
            and spec.name in supported_research
            and spec.name not in finished
            and spec.name not in running
            and ready(spec.produced_at)
            and prereqs_met(spec)
        ):
            grouped["research"].append(spec.name)
        elif spec.action == "morph_townhall" and ready(spec.morph_from, exact=True) and prereqs_met(spec):
            sources = [s for s in structures if isinstance(s, Mapping) and s.get("type") == spec.morph_from]
            if not sources or any(not s.get("morphing_to") for s in sources):
                grouped["morph_townhall"].append(spec.name)
    from sc2bench_env.catalog.presentation import ordered_target_names

    return {action: ordered_target_names(names, race=race, action=action)
            for action, names in grouped.items()}


def relevant_zone_ids(
    observation: Mapping[str, Any],
    previous: Optional[Mapping[str, Any]] = None,
) -> List[str]:
    """Zones needed for the current decision; the complete map remains queryable.

    Keep current army locations even without an explicit outbound order. Routine
    worker traffic and corridor adjacency do not make a zone relevant.
    """
    del previous  # Retained for compatibility with existing callers.
    zones = list(observation.get("zone_state") or [])
    selected: set[str] = set()
    opening = (observation.get("game") or {}).get("game_time_seconds") == 0
    for row in zones:
        zone_id = row.get("zone_id")
        if not isinstance(zone_id, str):
            continue
        # The map registry assigns this role only for a known start.
        if opening and row.get("zone_role") == "enemy_main":
            selected.add(zone_id)
        if row.get("known_owner") == "self":
            selected.add(zone_id)
        if row.get("known_owner") == "enemy":
            selected.add(zone_id)
        own = row.get("own_contents")
        units = own.get("units") if isinstance(own, Mapping) else None
        if isinstance(units, Mapping) and any(
            name not in {"scv", "probe", "drone", "mule", "larva"}
            and type(count) in {int, float} and count > 0
            for name, count in units.items()
        ):
            selected.add(zone_id)
        if row.get("visible_enemy_weapon_in_range"):
            selected.add(zone_id)
        if row.get("recent_enemy_contacts") or row.get("observed_enemy_losses"):
            selected.add(zone_id)
        if _positive_counts(row.get("visible_enemy_contents")) or _positive_counts(
            row.get("last_seen_enemy_contents")
        ):
            selected.add(zone_id)

    for row in (observation.get("combat") or {}).values():
        if not isinstance(row, Mapping):
            continue
        for key in ("target", "nearest_zone"):
            value = row.get(key)
            if isinstance(value, str) and value.startswith("zone_"):
                selected.add(value)

    for row in (observation.get("scouting") or {}).values():
        if not isinstance(row, Mapping):
            continue
        moving = row.get("moving_to")
        if isinstance(moving, str) and moving.startswith("zone_"):
            selected.add(moving)
        route = row.get("route")
        if isinstance(route, list):
            for item in route[:1]:
                if isinstance(item, str) and item.startswith("zone_"):
                    selected.add(item)

    return [row["zone_id"] for row in zones if row.get("zone_id") in selected]


def compact_map_control(
    map_control: Mapping[str, Any], relevant: Iterable[str]
) -> Dict[str, Any]:
    allowed = set(relevant)
    payload = dict(map_control)
    resources = []
    for row in map_control.get("base_resources") or []:
        if not isinstance(row, Mapping) or row.get("zone_id") not in allowed:
            continue
        # A missing marker means this is already a compact public row. Keeping
        # it makes compact_observation idempotent when an AgentInput view is
        # rendered again by an adapter.
        if row.get("resource_visibility") not in {None, "visible"}:
            continue
        # Initial totals, visibility and total geyser slots are stable or
        # derivable. Keep only the current values needed for a turn decision.
        resources.append({
            key: row.get(key)
            for key in (
                "zone_id", "minerals_remaining", "vespene_remaining",
                "owned_gas_structure_count", "available_geyser_slots",
            )
        })
    payload["base_resources"] = resources
    return payload


def compact_production(rows: Optional[Sequence[Mapping[str, Any]]]) -> Optional[List[dict[str, Any]]]:
    if rows is None:
        return None
    standard = {
        "facility", "ready_grounded", "techlab_hosts", "reactor_hosts",
        "capacity", "occupied_slots", "free_slots", "queue_capacity",
        "queued_orders", "free_queue_positions", "free_techlab_slots", "free_reactor_slots",
    }

    def meaningful(row: Mapping[str, Any]) -> bool:
        if any(
            type(item) in {int, float} and item > 0
            for key, item in row.items() if key != "facility"
        ):
            return True
        return any(
            key not in standard and item not in (None, "", False, 0, [], {})
            for key, item in row.items()
        )

    return [
        dict(row) for row in rows
        if row.get("facility") and meaningful(row)
    ]


def compact_observation(
    observation: Mapping[str, Any],
    previous: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Text-facing copy: full structured Observation is unchanged for tools."""
    payload = dict(observation)
    relevant = relevant_zone_ids(observation, previous)
    payload["relevant_zone_ids"] = relevant
    zones = observation.get("zone_state")
    if zones:
        payload["zone_state"] = [
            row for row in zones
            if isinstance(row, Mapping) and row.get("zone_id") in set(relevant)
        ]
        if isinstance(observation.get("map_control"), Mapping):
            payload["map_control"] = compact_map_control(observation["map_control"], relevant)

    # Economy already owns the live worker total. Do not repeat the same count
    # in Own Forces, while preserving it for partial observations without an
    # economy section.
    economy = observation.get("economy")
    worker_count = economy.get("worker_count") if isinstance(economy, Mapping) else None
    if isinstance(economy, Mapping) and isinstance(observation.get("own_forces"), Mapping):
        forces = dict(observation["own_forces"])
        workers = forces.get("workers")
        if (
            isinstance(workers, Mapping)
            and type(worker_count) is int
            and all(type(count) is int for count in workers.values())
            and sum(workers.values()) == worker_count
        ):
            forces.pop("workers", None)
        payload["own_forces"] = forces

    # Own Forces is the authoritative source for home-pool availability.
    # Combat still reports group_0's order and phase.
    if isinstance(observation.get("own_forces"), Mapping) and isinstance(
        observation.get("combat"), Mapping
    ):
        combat = {
            str(name): dict(row) if isinstance(row, Mapping) else row
            for name, row in observation["combat"].items()
        }
        brief_group_fields = {
            "status", "style", "target", "phase", "alive", "nearest_zone",
            "visible_enemy_nearby", "order_transition", "attack_result", "holding_seconds",
            "order_seconds", "search", "auto_defense_units", "recall", "withdraw_target",
            "auto_defense_targets", "contact_only_near_defenders",
            "members_by_zone", "regrouping", "pending_transfers", "battlecruiser_recovery",
            "below_half_health", "target_in_range", "only_defenders_in_range",
        }
        combat = {
            name: ({key: value for key, value in row.items() if key in brief_group_fields}
                   if isinstance(row, dict) else row)
            for name, row in combat.items()
        }
        home = combat.get("group_0")
        if isinstance(home, dict):
            free = observation["own_forces"].get("free")
            if isinstance(free, Mapping) and home.get("alive") == free:
                home.pop("alive", None)
                home.pop("assigned", None)
        payload["combat"] = combat
    if "production" in observation:
        payload["production"] = compact_production(observation.get("production"))
    if "production_priority" in observation:
        # Agent views and text rendering both pass through here. Keep every
        # order until rendering so a second pass cannot erase request counts.
        payload["production_priority"] = [
            dict(row) for row in observation.get("production_priority") or () if isinstance(row, Mapping)
        ]
    payload.pop("map_topology", None)
    race = "terran"
    game = observation.get("game")
    if isinstance(game, Mapping) and game.get("race"):
        race = str(game["race"])
    if observation.get("available_targets"):
        payload["available_targets"] = observation["available_targets"]
    else:
        try:
            payload["available_targets"] = available_targets(
                race=race,
                building=observation.get("building"),
                structures=observation.get("structures"),
                research=observation.get("research") if isinstance(observation.get("research"), Mapping) else None,
                units=_observation_units(observation),
                worker_count=worker_count,
                production=observation.get("production"),
            )
        except ValueError:
            payload["available_targets"] = {}
    return payload


def compact_production_priority(
    rows: Optional[Sequence[Mapping[str, Any]]],
) -> List[dict[str, Any]]:
    """Group adjacent requests for the detailed observation's totals table."""
    if rows and len(rows) >= LONG_PRODUCTION_QUEUE:
        return [dict(row) for row in rows if isinstance(row, Mapping)]
    grouped: List[dict[str, Any]] = []
    previous_key = None
    for row in rows or ():
        if not isinstance(row, Mapping):
            continue
        key = (
            row.get("action"), row.get("target"), row.get("to"),
            row.get("state"), row.get("waiting_for"), row.get("mechanism"),
            row.get("shortfall"),
        )
        if key != previous_key:
            item = dict(row)
            item.setdefault("request_count", 1)
            grouped.append(item)
            previous_key = key
            continue
        item = grouped[-1]
        item["request_count"] += row.get("request_count", 1)
        for name in (
            "remaining", "cancellable_count", "in_production",
            "waiting_to_produce", "requested_count", "actual_produced",
        ):
            left, right = item.get(name), row.get(name)
            if type(left) is int and type(right) is int:
                item[name] = left + right
            elif name in item or name in row:
                item[name] = None
        # Per-request fractions are misleading after aggregation. Totals above
        # retain the actionable paid and outstanding quantities.
        item.pop("order_progress", None)
    return grouped
