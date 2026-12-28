"""Read Sharpy/SC2 state into platform-facing counts."""
from __future__ import annotations


from typing import Any, Dict, List, Optional, Tuple

from sc2bench_env.backends.base import BackendSnapshot
from sc2bench_env.backends.sharpy.races.base import RaceAdapter
from sc2bench_env.backends.sharpy.structures import StructureRegistry
from sc2bench_env.backends.sharpy.zone_contents import (
    is_brief_enemy_contact,
    is_currently_visible_enemy,
    summarize_entities,
)
from sc2bench_env.backends.sharpy.zones import ZoneRegistry
from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon, observed_weapon_reaches

def _bump(counter: Dict[str, int], key: str, amount: int = 1) -> None:
    if not key:
        return
    counter[key] = counter.get(key, 0) + amount


def _build_site(target):
    """SC2 build orders use a point for placement or a tag for resuming work."""
    if isinstance(target, int):
        return target
    if hasattr(target, "x") and hasattr(target, "y"):
        return target.x, target.y
    return None


def _townhall_count(buildings: Dict[str, int], targets) -> Optional[int]:
    return None if targets is None else sum(int(buildings.get(key, 0)) for key in targets)


def _base_counts(townhalls) -> Tuple[Optional[int], Optional[int]]:
    """Split observed townhalls without treating an upgrade as a new expansion."""
    if townhalls is None or any(not isinstance(getattr(h, "is_ready", None), bool) for h in townhalls):
        return None, None

    try:
        from sharpy.plans.acts.expand import established_base_count

        ready = established_base_count(townhalls)
    except (ImportError, AttributeError, TypeError):
        return None, None  # Missing Sharpy or incomplete unit metadata.
    return ready, len(townhalls) - ready


def _gas_site_counts(gas_buildings) -> Tuple[Optional[int], Optional[int]]:
    """Count real structures independently of workers, safety and build orders."""
    if gas_buildings is None or any(not isinstance(getattr(s, "is_ready", None), bool) for s in gas_buildings):
        return None, None
    completed = [site for site in gas_buildings if site.is_ready]
    building = len(gas_buildings) - len(completed)
    operational = 0
    for site in completed:
        has_gas = getattr(site, "has_vespene", None)
        if not isinstance(has_gas, bool):
            remaining = getattr(site, "vespene_contents", None)
            if type(remaining) not in (int, float) or not 0 <= remaining < float("inf"):
                return None, building
            has_gas = remaining > 0
        operational += int(has_gas)
    return operational, building


def _buildable_gas_sites(ai) -> Optional[int]:
    """Count distinct BuildGas choices, before affordability or builder checks."""
    if getattr(ai, "vespene_geyser", None) is None:
        return None

    try:
        from sharpy.plans.acts.build_gas import BuildGas

        knowledge = getattr(ai, "knowledge", None)
        cache = getattr(knowledge, "unit_cache", None) or getattr(ai, "unit_cache", None)
        zones = getattr(knowledge, "zone_manager", None) or getattr(ai, "zone_manager", None)
        if cache is None or zones is None:
            return None
        # A single geyser may fall within range of multiple townhalls.
        return len({site.tag for site, _ in BuildGas.candidates(ai, cache, zones)})
    except (ImportError, AttributeError, LookupError, TypeError, ValueError, RuntimeError):
        return None  # Unavailable placement data does not prove zero sites.


def _include_hidden_workers(ai: Any, adapter: Any, units: Dict[str, int]) -> int:
    """SC2 omits workers inside gas structures from raw units temporarily.

    player_common.food_workers counts completed permanent workers (not MULEs
    or reserved production supply). Sharpy ActUnit uses the same counter, so
    absolute production targets and public inventory must use this count too.
    Keep real entity tags unchanged; a counter is not a fabricated unit tag.
    """
    name = {"terran": "scv", "protoss": "probe", "zerg": "drone"}.get(getattr(adapter, "race_name", None))
    reported = getattr(ai, "supply_workers", None)
    if name is None or type(reported) not in (int, float) or not 0 <= reported < float("inf"):
        return 0
    visible = int(units.get(name, 0))
    total = max(visible, int(reported))
    if total > visible:
        units[name] = total
    return total - visible


def _worker_assignment(ai: Any, total_workers: int, *, hidden_workers: int = 0,
                       gas_workers=None) -> Optional[Dict[str, int]]:
    """Count current permanent-worker orders."""
    workers = getattr(ai, "workers", None)
    if workers is None:
        return None
    mineral_tags = {
        int(resource.tag) for resource in (getattr(ai, "mineral_field", None) or [])
        if getattr(resource, "tag", None) is not None
    }
    gas_tags = {
        int(resource.tag) for resource in (getattr(ai, "gas_buildings", None) or [])
        if getattr(resource, "tag", None) is not None
    }
    on_minerals = 0
    on_vespene = 0
    for worker in workers:
        if bool(getattr(worker, "is_gathering", False)):
            target = getattr(worker, "order_target", None)
            if isinstance(target, int) and target in gas_tags:
                on_vespene += 1
                if gas_workers is not None and hasattr(worker, "tag"):
                    gas_workers.add(worker.tag)
            elif isinstance(target, int) and target in mineral_tags:
                on_minerals += 1
        elif bool(getattr(worker, "is_returning", False)):
            if bool(getattr(worker, "is_carrying_vespene", False)):
                on_vespene += 1
            elif bool(getattr(worker, "is_carrying_minerals", False)):
                on_minerals += 1
    # Hidden gas workers have no raw order. Use the own refinery's native
    # harvester count only to attribute the missing inventory, not to overwrite
    # observed workers' orders or count the same worker twice.
    gas_assigned = sum(max(0, int(getattr(resource, "assigned_harvesters", 0) or 0))
                       for resource in (getattr(ai, "gas_buildings", None) or []))
    on_vespene += min(max(0, int(hidden_workers)), max(0, gas_assigned - on_vespene))
    assigned = min(max(0, int(total_workers)), on_minerals + on_vespene)
    # Loaded, constructing, moving, scouting and idle workers are all "other".
    # Clamp protects the public invariant if a transient client frame reports
    # more worker orders than living permanent-worker inventory.
    if on_minerals + on_vespene > assigned:
        overflow = on_minerals + on_vespene - assigned
        trim_gas = min(on_vespene, overflow)
        on_vespene -= trim_gas
        on_minerals -= overflow - trim_gas
    return {
        "workers_on_minerals": on_minerals,
        "workers_on_vespene": on_vespene,
        "workers_other": max(0, int(total_workers) - on_minerals - on_vespene),
    }


def _worker_limit_rows(ai, own_by_zone):
    """Expose current assignment restrictions using the same zones as the inventory."""
    if getattr(ai, "bench_worker_distribution", None) is None:
        return []
    from sc2bench_env.backends.sharpy.worker_distribution import worker_assignment_limits

    if ai.workers and not any(not hall.is_flying for hall in ai.townhalls.ready):
        return [{"reason": "no_dropoff"}]
    limits = worker_assignment_limits(ai)
    if not limits:
        return []
    gas = {site.tag for site in ai.gas_buildings}
    rows = []
    for zone_id, entities in own_by_zone.items():
        affected = {("gas" if site.tag in gas else "minerals", limits[site.tag])
                    for site in entities if getattr(site, "tag", None) in limits}
        rows.extend({"zone_id": zone_id, "resource": resource, "reason": reason}
                    for resource, reason in sorted(affected))
    return rows


def _ideal_harvester_total(structures: Any) -> Optional[int]:
    """Sum SC2's current UI saturation values for completed structures."""
    if structures is None:
        return None
    ready = getattr(structures, "ready", None)
    completed = list(ready) if ready is not None else [
        structure for structure in structures
        if bool(getattr(structure, "is_ready", False))
    ]
    values = [getattr(structure, "ideal_harvesters", None) for structure in completed]
    if any(item is None for item in values):
        return None
    return sum(max(0, int(item)) for item in values)


def _structure_type_name(structure) -> str:
    return str(getattr(getattr(structure, "type_id", None), "name", "")).upper()


def _count_new_passengers(
    carriers,
    *,
    adapter,
    units: Dict[str, int],
    unavailable_army: Dict[str, int],
    ready_unit_tags: Dict[str, List[int]],
    counted_tags: set,
    garrison: Dict[str, int] | None = None,
) -> None:
    """Add passengers that are not already present as on-map units."""
    garrison_tags: set[int] = set()
    for carrier in carriers:
        for passenger in getattr(carrier, "passengers", []) or []:
            tag = getattr(passenger, "tag", None)
            if tag is None:
                continue
            tag = int(tag)
            type_name = getattr(getattr(passenger, "type_id", None), "name", "")
            name = adapter.normalize_unit_name(type_name)
            if name is None:
                continue
            if garrison is not None and _structure_type_name(carrier) == "BUNKER" and tag not in garrison_tags:
                garrison_tags.add(tag)
                _bump(garrison, name)
            if tag in counted_tags:
                continue
            counted_tags.add(tag)
            _bump(units, name)
            ready_unit_tags.setdefault(name, []).append(tag)
            if name not in {"scv", "probe", "drone", "mule"}:
                _bump(unavailable_army, name)


def _visible_weapon_enemies(ai) -> List[Any]:
    """Exclude fog memory and inactive weapons from the platform threat view."""
    enemies = getattr(ai, "all_enemy_units", None)
    if enemies is None:
        enemies = list(getattr(ai, "enemy_units", []) or []) + list(
            getattr(ai, "enemy_structures", []) or []
        )
    return [enemy for enemy in enemies
            if getattr(enemy, "is_visible", False)
            and not getattr(enemy, "is_memory", False)
            and not getattr(enemy, "is_snapshot", False)
            and not getattr(enemy, "is_hallucination", False)
            and has_active_weapon(enemy)]


def _zone_has_visible_weapon_threat(zone, enemies, unit_values) -> bool:
    """Current weapon-range threat, not relative power or proof of damage.

    Targets include workers and buildings. Check all visible enemies, not only
    the zone's enemy list, so weapons can threaten across a zone boundary.
    Spell-only threats and hidden enemies are not inferred by this predicate.
    """
    for own in getattr(zone, "our_units", []) or []:
        for enemy in enemies:
            if observed_weapon_reaches(enemy, own, unit_values):
                return True
    return False


def _group0_contact(ai, observed_enemies) -> bool:
    """The home controller runs after snapshot collection, so its flag is one frame old."""
    gather = getattr(ai, "bench_home_gather", None)
    if gather is None or not any(is_currently_visible_enemy(e) for e in observed_enemies):
        return False
    members = gather.pool_units()
    if not members:
        return False

    from sc2bench_env.backends.sharpy.combat_styles import visible_combat_enemies
    from sc2bench_env.backends.sharpy.gather import HOME_DEFEND_RADIUS

    point = getattr(ai, "bench_group0_home_point", None)
    if point is not None and any(is_currently_visible_enemy(e) and e.distance_to(point) <= HOME_DEFEND_RADIUS
                                 for e in observed_enemies):
        return True
    return any(is_currently_visible_enemy(e) for member in members for e in visible_combat_enemies(ai, member))


def _known_zone_owner(zone) -> str:
    """Confirmed townhall ownership; never Sharpy's strategic presumption."""
    if getattr(zone, "our_townhall", None) is not None:
        return "self"
    if getattr(zone, "enemy_townhall", None) is not None:
        return "enemy"
    return "unconfirmed"


def _entity_key(entity: Any) -> Tuple[str, int]:
    tag = getattr(entity, "tag", None)
    return ("tag", int(tag)) if tag is not None else ("object", id(entity))


def _distance_to_center(entity: Any, center: Any) -> float:
    try:
        return float(entity.distance_to(center))
    except Exception:
        position = getattr(entity, "position", entity)
        try:
            return float(center.distance_to(position))
        except Exception:
            ex = float(getattr(position, "x", 0.0))
            ey = float(getattr(position, "y", 0.0))
            return ((ex - float(center.x)) ** 2 + (ey - float(center.y)) ** 2) ** 0.5


def _assign_entities_to_zones(
    zones: List[Any],
    zone_ids: List[str],
    entities: List[Any],
    *,
    membership_attribute: str,
) -> Dict[str, List[Any]]:
    """Use Sharpy membership first and give every remaining entity a Zone.

    Nearest-center fallback prevents mobile units between expansion radii from
    silently disappearing from the platform's map abstraction.
    """
    assigned: Dict[str, List[Any]] = {zone_id: [] for zone_id in zone_ids}
    allowed = {_entity_key(entity): entity for entity in entities}
    seen = set()
    for zone, zone_id in zip(zones, zone_ids):
        for entity in list(getattr(zone, membership_attribute, None) or []):
            key = _entity_key(entity)
            if key not in allowed or key in seen:
                continue
            assigned[zone_id].append(allowed[key])
            seen.add(key)
    for key, entity in allowed.items():
        if key in seen or not zones:
            continue
        index = min(
            range(len(zones)),
            key=lambda value: _distance_to_center(
                entity, getattr(zones[value], "center_location")
            ),
        )
        assigned[zone_ids[index]].append(entity)
        seen.add(key)
    return assigned


def _place_loaded_passengers_with_transport(
    assigned: Dict[str, List[Any]],
) -> None:
    """Move every loaded passenger to its transport's Zone and count it once."""
    passenger_targets: Dict[Tuple[str, int], Tuple[str, Any]] = {}
    for zone_id, entities in assigned.items():
        for transport in list(entities):
            for passenger in list(getattr(transport, "passengers", None) or []):
                passenger_targets[_entity_key(passenger)] = (zone_id, passenger)
    if not passenger_targets:
        return
    cargo_keys = set(passenger_targets)
    for zone_id, entities in assigned.items():
        assigned[zone_id] = [entity for entity in entities
                             if _entity_key(entity) not in cargo_keys]
    for _key, (zone_id, passenger) in passenger_targets.items():
        assigned[zone_id].append(passenger)


def read_snapshot(
    ai,
    adapter: RaceAdapter,
    *,
    zone_registry: Optional[ZoneRegistry] = None,
    structure_registry: Optional[StructureRegistry] = None,
) -> Tuple[BackendSnapshot, Dict[str, int], Dict[str, int], Dict[str, int]]:
    """Return snapshot plus in-progress counts.

    Returns:
        snapshot, in_production_units, in_progress_buildings, in_progress_research
    """
    units: Dict[str, int] = {}
    buildings: Dict[str, int] = {}
    in_production_units: Dict[str, int] = {}
    in_progress_buildings: Dict[str, int] = {}
    in_progress_research: Dict[str, int] = {}
    workers_en_route: Dict[str, int] = {}
    active_sites = set()
    unknown_structures: List[str] = []
    unknown_units: List[str] = []
    townhall_rows: List[Tuple[int, str]] = []
    morphs_by_tag: Dict[int, str] = {}
    ready_unit_tags: Dict[str, List[int]] = {}
    building_entity_tags: Dict[str, List[int]] = {}
    unavailable_army: Dict[str, int] = {}
    home_defense: Dict[str, int] = {}
    outside_pool: Dict[str, int] = {}
    # Mission members already report their temporary assignment in their group.
    home_defenders = set(getattr(ai, "bench_emergency_defense_tags", ()) or ())
    home_defenders.difference_update(getattr(ai, "bench_combat_tags", ()) or ())
    releasable_morph_sources: Dict[str, int] = {}
    townhall_targets = getattr(adapter, "townhall_targets", None)
    warpgate_completed = 0
    warpgate_under_construction = 0
    morph_tags = set(getattr(ai, "bench_morph_tags", set()) or ())

    for unit in ai.structures:
        raw_type_name = str(getattr(unit.type_id, "name", ""))
        name = adapter.normalize_unit_name(raw_type_name)
        if raw_type_name == "WARPGATE" and getattr(adapter, "race_name", None) == "protoss":
            # Warp Gates share the Gateway production identity, but remain a
            # distinct observed structure and build target.
            name = "warpgate"
        if name is None:
            unknown_structures.append(str(unit.type_id.name))
            continue
        building_entity_tags.setdefault(name, []).append(int(unit.tag))
        if raw_type_name == "WARPGATE":
            if unit.build_progress < 1:
                warpgate_under_construction += 1
            else:
                warpgate_completed += 1
        if unit.build_progress < 1:
            _bump(in_progress_buildings, name)
            active_sites.add((name, int(unit.tag)))
            point = _build_site(getattr(unit, "position", None))
            if point is not None:
                active_sites.add((name, point))
                # Gas orders keep the original geyser tag after the building
                # has appeared with its own, different tag.
                if name in {"refinery", "assimilator", "extractor"}:
                    for geyser in getattr(ai, "vespene_geyser", ()):
                        if _build_site(geyser.position) == point:
                            active_sites.add((name, geyser.tag))
                            break
            if townhall_targets is not None and name in townhall_targets:
                _bump(in_progress_buildings, "base")
        else:
            _bump(buildings, name)
            if townhall_targets is not None and name in townhall_targets:
                townhall_rows.append((int(unit.tag), name))
                if getattr(unit, "orders", ()):
                    from sc2bench_env.backends.sharpy.acts import townhall_morph_destination
                    destination = townhall_morph_destination(unit)
                    if destination:
                        morphs_by_tag[int(unit.tag)] = destination

    for unit in ai.units:
        if unit.is_structure:
            continue
        pending_units = getattr(adapter, "unit_production_counts", None)
        if callable(pending_units):
            for target, count in pending_units(unit, getattr(ai, "_game_data", None)).items():
                _bump(in_production_units, target, count)
        name = adapter.normalize_unit_name(unit.type_id.name)
        if name is None:
            unknown_units.append(str(unit.type_id.name))
            continue
        if unit.build_progress < 1:
            continue
        _bump(units, name)
        ready_unit_tags.setdefault(name, []).append(int(unit.tag))
        if name not in {"scv", "probe", "drone", "mule"}:
            from sc2bench_env.backends.sharpy.combat_styles import available_for_mission

            pool_tags = getattr(ai, "bench_group0_tags", None)
            excluded_fn = getattr(adapter, "home_gather_excluded", None)
            excluded = set(excluded_fn()) if callable(excluded_fn) else set()
            in_home_pool = pool_tags is None or unit.tag in pool_tags or name in excluded
            mission_available = in_home_pool and available_for_mission(
                unit, getattr(ai, "roles", None), getattr(ai, "bench_combat_tags", set()))
            if not mission_available or int(unit.tag) in morph_tags:
                _bump(unavailable_army, name)
                if unit.tag in home_defenders:
                    _bump(home_defense, name)
                elif (not in_home_pool and unit.tag not in morph_tags
                      and unit.tag not in getattr(ai, "bench_combat_tags", ())):
                    _bump(outside_pool, name)
            if mission_available and int(unit.tag) in morph_tags:
                orders = getattr(unit, "orders", ()) or ()
                if not any("MORPH" in str(getattr(getattr(o.ability, "id", None), "name", "")) for o in orders):
                    _bump(releasable_morph_sources, name)

        # An SCV keeps its build order during construction. Only an order for
        # a different site can be en route for the next request of that type.
        resolve_build = getattr(adapter, "worker_build_target", None)
        if callable(resolve_build):
            for order in getattr(unit, "orders", []) or []:
                target = resolve_build(name, order)
                if target and (target, _build_site(getattr(order, "target", None))) not in active_sites:
                    _bump(workers_en_route, target)

    # Loaded passengers and bunker Marines disappear from ai.units but remain living.
    visible_tags = {int(unit.tag) for unit in ai.units}
    bunker_garrison: Dict[str, int] = {}
    bunkers = [
        structure for structure in getattr(ai, "structures", []) or []
        if _structure_type_name(structure) == "BUNKER"
        and float(getattr(structure, "build_progress", 1) or 0) >= 1
    ]
    _count_new_passengers(
        list(ai.units) + bunkers,
        adapter=adapter,
        units=units,
        unavailable_army=unavailable_army,
        ready_unit_tags=ready_unit_tags,
        counted_tags=set(visible_tags),
        garrison=bunker_garrison,
    )
    hidden_workers = _include_hidden_workers(ai, adapter, units)

    for structure in ai.structures.ready:
        for order in structure.orders:
            resolve_order = getattr(adapter, "production_order_target", None)
            decoded = (resolve_order(order, getattr(ai, "_game_data", None))
                       if callable(resolve_order) else None)
            if decoded is not None:
                action, target = decoded
                counters = {"train": in_production_units, "build": in_progress_buildings,
                            "research": in_progress_research}
                _bump(counters[action], target)

    upgrades: List[str] = []
    normalize_upgrade = getattr(adapter, "normalize_upgrade_name", None)
    for upgrade in getattr(ai, "state", None).upgrades if getattr(ai, "state", None) else []:
        name = None
        raw = getattr(upgrade, "name", str(upgrade))
        if callable(normalize_upgrade):
            name = normalize_upgrade(raw)
        if name:
            upgrades.append(name)

    townhall_units = getattr(ai, "townhalls", None)
    base_count = len(townhall_units) if townhall_units is not None else _townhall_count(buildings, townhall_targets)

    zone_manager = getattr(ai, "zone_manager", None)
    expansion_zones = list(getattr(zone_manager, "expansion_zones", None) or [])
    enemies = _visible_weapon_enemies(ai)
    unit_values = getattr(getattr(ai, "knowledge", None), "unit_values", None)
    if unit_values is None:
        unit_values = getattr(ai, "unit_values", None)
    centers = []
    observed_zones: List[Any] = []
    registry = zone_registry or ZoneRegistry()
    registry.sync_roles(ai, zone_manager, expansion_zones)
    zone_rows: List[Dict[str, Any]] = []
    base_resources: List[Dict[str, Any]] = []
    for zone in expansion_zones:
        center = getattr(zone, "center_location", None)
        if center is None:
            continue
        observed_zones.append(zone)
        centers.append((float(center.x), float(center.y)))
        known_owner = _known_zone_owner(zone)
        is_visible = getattr(ai, "is_visible", lambda position: False)
        row: Dict[str, Any] = {
            "zone_id": "",
            "zone_role": registry.role_for_center(float(center.x), float(center.y)),
            "known_owner": known_owner,
            "vision_state": "visible" if is_visible(center) else "fogged",
            "visible_enemy_weapon_in_range": _zone_has_visible_weapon_threat(
                zone, enemies, unit_values
            ),
        }
        zone_rows.append(row)
        base_resources.append(registry.resources.read_zone(ai, zone))
    zones = registry.sync_from_centers(centers)
    group0_zone_id = None
    group0_home = getattr(ai, "bench_group0_home_point", None)
    group0_base = getattr(ai, "bench_group0_home_zone", None)
    base_index = next((i for i, zone in enumerate(observed_zones) if zone is group0_base), None)
    if base_index is not None:
        # The station can be closer to a neighboring expansion's center while
        # still defending this base. Report the executor's base, not that neighbor.
        group0_zone_id = zones[base_index]
    elif group0_home is not None and observed_zones:
        index = min(
            range(len(observed_zones)),
            key=lambda i: observed_zones[i].center_location.distance_to(group0_home),
        )
        group0_zone_id = zones[index]

    own_entities = list(getattr(ai, "units", None) or []) + list(
        getattr(ai, "structures", None) or []
    )
    own_by_zone = _assign_entities_to_zones(
        observed_zones, zones, own_entities, membership_attribute="our_units"
    )
    _place_loaded_passengers_with_transport(own_by_zone)
    own_zones = {unit.tag: zone for zone, entities in own_by_zone.items() for unit in entities
                 if getattr(unit, "tag", None) is not None}
    mule_tags = set(ready_unit_tags.get("mule", ()))
    total_workers = sum(int(units.get(name, 0)) for name in ("scv", "probe", "drone"))
    gas_workers = set()
    worker_assignment = _worker_assignment(ai, total_workers, hidden_workers=hidden_workers,
                                           gas_workers=gas_workers)
    worker_limits = _worker_limit_rows(ai, own_by_zone)
    registry.observe_units(
        {tag: name for name, tags in ready_unit_tags.items()
         if name != "mule" for tag in tags},
        getattr(getattr(ai, "state", None), "dead_units", ()) or (),
        {tag: own_zones[tag] for tag in mule_tags if tag in own_zones},
        own_zones=own_zones,
        completed_buildings={tag: name for name, tags in building_entity_tags.items()
                             for tag in tags if (name, tag) not in active_sites},
        gas_workers=gas_workers, hidden_workers=hidden_workers,
    )
    all_enemy_entities = getattr(ai, "all_enemy_units", None)
    if all_enemy_entities is None:
        all_enemy_entities = list(getattr(ai, "enemy_units", None) or []) + list(
            getattr(ai, "enemy_structures", None) or []
        )
    observed_enemy_entities = [
        entity for entity in all_enemy_entities
        if is_currently_visible_enemy(entity) or is_brief_enemy_contact(entity)
    ]
    enemy_by_zone = _assign_entities_to_zones(
        observed_zones,
        zones,
        observed_enemy_entities,
        membership_attribute="known_enemy_units",
    )
    enemy_views = registry.enemies.observe(
        ai=ai,
        adapter=adapter,
        visible_by_zone=enemy_by_zone,
        now=float(getattr(ai, "time", 0.0) or 0.0),
    )
    for zone_id, row in zip(zones, zone_rows):
        row["zone_id"] = zone_id
        row["own_contents"] = summarize_entities(own_by_zone[zone_id], adapter, own=True)
        row.update(enemy_views[zone_id])
    for zone_id, row in zip(zones, base_resources):
        row["zone_id"] = zone_id
    from sc2bench_env.backends.sharpy.zone_topology import read_topology
    from sc2bench_env.backends.sharpy.terrain_topology import read_terrain_facts

    map_topology = read_topology(registry, observed_zones)
    terrain = read_terrain_facts(ai, registry)
    if terrain["ramps"]:
        map_topology["ramps"] = terrain["ramps"]
    for row in zone_rows:
        local_ramps = terrain["zone_ramps"].get(row["zone_id"], [])
        if local_ramps:
            row["ramps"] = local_ramps
    zones_under_attack = [
        row["zone_id"] for row in zone_rows if row["visible_enemy_weapon_in_range"]
    ]
    own_zone_count = sum(1 for row in zone_rows if row["known_owner"] == "self")
    enemy_zone_count = sum(1 for row in zone_rows if row["known_owner"] == "enemy")
    unconfirmed_zone_count = sum(1 for row in zone_rows if row["known_owner"] == "unconfirmed")
    supply_workers = int(getattr(
        ai, "supply_workers", sum(units.get(name, 0) for name in ("scv", "probe", "drone"))
    ) or 0)
    supply_army = int(getattr(ai, "supply_army", 0) or 0)
    gas_buildings = getattr(ai, "gas_buildings", None)
    bases_ready, bases_building = _base_counts(townhall_units)
    gas_operational, gas_building = _gas_site_counts(gas_buildings)
    mineral_worker_saturation = _ideal_harvester_total(townhall_units)
    vespene_worker_saturation = _ideal_harvester_total(gas_buildings)
    # Sharpy's default IncomeCalculator estimates collection from assigned
    # harvesters. The SC2 score exposes the observed collection rate directly.
    score = getattr(getattr(ai, "state", None), "score", None)
    mineral_rate = getattr(score, "collection_rate_minerals", None)
    vespene_rate = getattr(score, "collection_rate_vespene", None)
    mineral_per_min = round(float(mineral_rate), 1) if mineral_rate is not None else None
    vespene_per_min = round(float(vespene_rate), 1) if vespene_rate is not None else None

    struct_registry = structure_registry or StructureRegistry()
    structures = struct_registry.sync_townhalls(townhall_rows)
    for row in structures:
        destination = morphs_by_tag.get(struct_registry.tag_for_id(row["id"]))
        if destination:
            row["morphing_to"] = destination

    read_abilities = getattr(adapter, "read_ability_facts", None)
    ability_facts = read_abilities(ai, buildings) if callable(read_abilities) else {}
    under_construction = {
        key: value for key, value in in_progress_buildings.items() if key not in {"base"}
    }

    snapshot = BackendSnapshot(
        game_time_seconds=float(getattr(ai, "time", 0.0) or 0.0),
        minerals=int(getattr(ai, "minerals", 0) or 0),
        vespene=int(getattr(ai, "vespene", 0) or 0),
        supply_used=int(getattr(ai, "supply_used", 0) or 0),
        supply_cap=int(getattr(ai, "supply_cap", 0) or 0),
        units=units,
        buildings=buildings,
        info={
            # Audit metadata only; Environment does not include it in model Observation.
            "game_version": getattr(getattr(getattr(ai, "knowledge", None),
                                            "version_manager", None), "full_version", None) or None,
            "identified_enemy_race": _identified_enemy_race(ai),
            "production": _production_capacity(ai, adapter),
            "backend": "sharpy",
            "ready_unit_tags": ready_unit_tags,
            "building_entity_tags": building_entity_tags,
            "unavailable_army": unavailable_army,
            **({"home_defense": home_defense} if home_defense else {}),
            **({"outside_pool": outside_pool} if outside_pool else {}),
            **({"releasable_morph_sources": releasable_morph_sources} if releasable_morph_sources else {}),
            "bunker_garrison": bunker_garrison,
            "group0_engaged": _group0_contact(ai, observed_enemy_entities),
            "group0_zone_id": group0_zone_id,
            "base_count": base_count,
            "bases_ready": bases_ready,
            "bases_building": bases_building,
            "gas_sites_operational": gas_operational,
            "gas_sites_building": gas_building,
            "gas_sites_buildable": _buildable_gas_sites(ai),
            "upgrades": sorted(set(upgrades)),
            "zones": zones,
            "zones_under_attack": zones_under_attack,
            "zone_state": zone_rows,
            "base_resources": base_resources,
            "structures": structures,
            **ability_facts,
            **(
                {
                    "warpgate_completed": warpgate_completed,
                    "warpgate_under_construction": warpgate_under_construction,
                }
                if getattr(adapter, "race_name", None) == "protoss" else {}
            ),
            "under_construction": under_construction,
            "workers_en_route": dict(workers_en_route),
            "in_production_units": dict(in_production_units),
            "in_progress_buildings": dict(in_progress_buildings),
            "in_progress_research": dict(in_progress_research),
            "unknown_structures": sorted(set(unknown_structures)),
            "unknown_units": sorted(set(unknown_units)),
            "supply_workers": supply_workers,
            "supply_army": supply_army,
            **(worker_assignment or {
                "workers_on_minerals": None,
                "workers_on_vespene": None,
                "workers_other": None,
            }),
            "mineral_worker_saturation": mineral_worker_saturation,
            "vespene_worker_saturation": vespene_worker_saturation,
            **({"worker_assignment_limits": worker_limits} if worker_limits else {}),
            "mineral_income_per_minute": mineral_per_min,
            "vespene_income_per_minute": vespene_per_min,
            "known_enemy_base_count": enemy_zone_count,
            "own_base_count": own_zone_count,
            "unconfirmed_expansion_count": unconfirmed_zone_count,
            "map_topology": map_topology,
        },
    )
    if registry.army_losses:
        snapshot.info["army_losses"] = dict(registry.army_losses)
    if registry.losses_by_zone:
        snapshot.info["losses_by_zone"] = {z: dict(row) for z, row in registry.losses_by_zone.items()}
    if registry.mule_arrivals:
        snapshot.info["mule_arrivals"] = dict(registry.mule_arrivals)
    return snapshot, in_production_units, in_progress_buildings, in_progress_research


def _identified_enemy_race(ai):
    # python-sc2 updates enemy_race after seeing a Random opponent's units.
    name = str(getattr(getattr(ai, "enemy_race", None), "name", "")).lower()
    return name if name in {"terran", "protoss", "zerg"} else None


def _production_capacity(ai, adapter):
    """Delegate race-specific queue facts; never fall back to Terran rules."""
    reader = getattr(adapter, "read_production_capacity", None)
    return reader(ai) if callable(reader) else None
