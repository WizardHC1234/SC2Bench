"""Instant / ability-style Sharpy acts used by the platform adapter."""
from __future__ import annotations


from math import floor, isfinite
from typing import Dict, List, Mapping, Optional, Sequence

from sc2.data import ActionResult
from sc2.ids.ability_id import AbilityId
from sc2.ids.buff_id import BuffId
from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sharpy.plans.acts import ActBase

from sc2bench_env.backends.sharpy.combat_styles import unit_available_for_background
from sc2bench_env.backends.sharpy.races.terran_production import mule_mineral_lines
from sc2bench_env.backends.sharpy.worker_scout import ScoutApproach
from sc2bench_env.catalog.registry import get_target
from sc2bench_env.interface.actions import ScoutRoute
from sc2bench_env.runtime.scouting import order_expansions

_MULE_ENERGY = float(get_target("call_mule", race="terran").energy)
_SCAN_ENERGY = float(get_target("scan", race="terran").energy)
_SUPPLY_DROP_ENERGY = float(get_target("supply_drop", race="terran").energy)
_CHRONO_ENERGY = float(get_target("chrono_boost", race="protoss").energy)
_INJECT_ENERGY = float(get_target("inject_larva", race="zerg").energy)
_TUMOR_ENERGY = float(get_target("spawn_creep_tumor", race="zerg").energy)
_TOWNHALL_BUILD = frozenset({
    AbilityId.TERRANBUILD_COMMANDCENTER,
    AbilityId.PROTOSSBUILD_NEXUS,
    AbilityId.ZERGBUILD_HATCHERY,
})


def available_orbitals(ai, energy: float = 0):
    """Do not reuse a caster whose energy/action is still from this frame.

    BurnySC2 records queued unit tags immediately, but observes energy changes
    on the next frame. One cast per Orbital per frame avoids conflicting orders;
    another Orbital remains independently available (energy cannot be pooled).
    """
    used = getattr(ai, "unit_tags_received_action", set())
    return [orbital for orbital in ai.structures(UnitTypeId.ORBITALCOMMAND).ready
            if orbital.tag not in used and orbital.energy >= energy]


_UPGRADE_SPECS = {
    "orbital_command": (
        UnitTypeId.COMMANDCENTER,
        AbilityId.UPGRADETOORBITAL_ORBITALCOMMAND,
        UnitTypeId.ORBITALCOMMAND,
    ),
    "planetary_fortress": (
        UnitTypeId.COMMANDCENTER,
        AbilityId.UPGRADETOPLANETARYFORTRESS_PLANETARYFORTRESS,
        UnitTypeId.PLANETARYFORTRESS,
    ),
    "lair": (
        UnitTypeId.HATCHERY,
        AbilityId.UPGRADETOLAIR_LAIR,
        UnitTypeId.LAIR,
    ),
    "hive": (
        UnitTypeId.LAIR,
        AbilityId.UPGRADETOHIVE_HIVE,
        UnitTypeId.HIVE,
    ),
}


def townhall_morph_destination(unit) -> Optional[str]:
    """The source building remains visible while its upgrade is running."""
    for order in getattr(unit, "orders", ()):
        ability = getattr(getattr(order, "ability", None), "id", None)
        for name, (source, upgrade, _) in _UPGRADE_SPECS.items():
            if unit.type_id == source and ability == upgrade:
                return name
    return None


def _scan_hotspot_position(hotspot) -> Optional[Point2]:
    """Sharpy returns HeatArea.center despite annotating its API as Point2.

    Older forks can expose .position instead. Never pass an opaque heat-area
    object (or a non-finite point) to BurnySC2's unit-command target validator.
    """
    for candidate in (hotspot, getattr(hotspot, "center", None),
                      getattr(hotspot, "position", None)):
        if isinstance(candidate, Point2) and isfinite(candidate.x) and isfinite(candidate.y):
            return candidate
    return None


class _ObservedAbilityAct(ActBase):
    """Confirm a queued cast from a buff, new own entity, or scanner effect."""

    def __init__(self):
        super().__init__()
        self._pending_cast = None
        self.waiting_reason = None

    def _queue_cast(self, caster, ability, target, *, buff=None, unit_types=(), effect=None):
        own = list(self.ai.all_own_units)
        point = getattr(target, "position", target)
        if caster(ability, target):
            self._pending_cast = {
                "caster": caster.tag, "ability": ability,
                "target": getattr(target, "tag", None), "point": point,
                "buff": buff, "unit_types": unit_types, "effect": effect,
                "old_tags": {unit.tag for unit in own},
                "time": float(self.ai.time), "energy": float(caster.energy),
            }
        return False

    def _observe_cast(self):
        pending = self._pending_cast
        if pending is None:
            return None
        own = {unit.tag: unit for unit in self.ai.all_own_units}
        caster = own.get(pending["caster"])
        target = own.get(pending["target"])
        now = float(self.ai.time)
        if now <= pending["time"]:
            return False
        errors = getattr(getattr(self.ai, "state", None), "action_errors", ())
        if any(error.unit_tag == pending["caster"] and error.ability_id == pending["ability"].value
               for error in errors):
            self._pending_cast = None
            return False
        confirmed = target is not None and pending["buff"] is not None and _has_buff(target, pending["buff"])
        if pending["unit_types"]:
            confirmed = any(unit.tag not in pending["old_tags"]
                            and unit.type_id in pending["unit_types"]
                            and unit.distance_to(pending["point"]) <= 3 for unit in own.values())
        if pending["effect"] is not None and caster is not None:
            # Debit plus effect also distinguishes a new scan at an already
            # scanned location. Energy alone is never cast confirmation.
            confirmed = caster.energy < pending["energy"] - _SCAN_ENERGY / 2 and any(
                effect.id == pending["effect"] and any(
                    point.distance_to(pending["point"]) <= 1 for point in effect.positions)
                for effect in getattr(self.ai.state, "effects", ()))
        if confirmed:
            # Keep the observed target's type even if it disappears before the next decision.
            self.confirmed_target_type = getattr(target, "type_id", None)
            self._done = True
            self._pending_cast = None
            return True
        if caster is None:
            self.failure_reason = "caster_lost_before_cast_confirmation"
            self._pending_cast = None
            return True
        if pending['target'] is not None and pending['buff'] is not None and target is None:
            self.failure_reason = 'target_lost_before_cast_confirmation'
            self._pending_cast = None
            return True
        has_order = any(order.ability.id == pending["ability"] for order in caster.orders)
        if now - pending["time"] >= 5 and not has_order:
            self.failure_reason = ('cast_interrupted_by_combat' if pending.get('interrupted_by_combat')
                                   else 'cast_effect_not_observed')
            self._pending_cast = None
            return True
        else:
            self.ai.unit_tags_received_action.add(caster.tag)
        return False


class ActScanZone(_ObservedAbilityAct):
    """Cast one Scanner Sweep on a stable zone_id when an Orbital has energy."""

    def __init__(self, zone_id: str):
        super().__init__()
        self.zone_id = zone_id
        self._done = False
        self.failure_reason: Optional[str] = None

    async def execute(self) -> bool:
        if self._done or self.failure_reason:
            return True
        observed = self._observe_cast()
        if observed is not None:
            return observed

        registry = getattr(self.ai, "zone_registry", None)
        zone = None
        target: Optional[Point2] = None
        if registry is not None:
            zone = registry.resolve_zone(self.zone_manager, self.zone_id)
            if zone is not None:
                # Prefer enemy heat inside the zone when HeatMap is available.
                manager = None
                try:
                    from sharpy.managers.extensions import HeatMapManager

                    manager = self.knowledge.get_manager(HeatMapManager)
                except Exception:
                    manager = None
                if manager is not None and hasattr(manager, "get_zones_hotspot"):
                    hotspot = manager.get_zones_hotspot([zone])
                    target = _scan_hotspot_position(hotspot)
                if target is None:
                    target = zone.center_location
            else:
                center = registry.center_for(self.zone_id)
                if center is not None:
                    target = Point2(center)

        if target is None:
            self.failure_reason = f"invalid_zone:{self.zone_id}"
            return True

        for orbital in available_orbitals(self.ai, _SCAN_ENERGY):
            return self._queue_cast(orbital, AbilityId.SCANNERSWEEP_SCAN, target, effect=EffectId.SCANNERSWEEP)
        return False


class ActMorphTownhall(ActBase):
    """Morph a specific town hall identified by stable structure id."""

    def __init__(self, structure_id: str, to: str):
        super().__init__()
        self.structure_id = structure_id
        self.to = to
        self._done = False
        self.failure_reason: Optional[str] = None

    def has_observed_start(self) -> bool:
        """Only a native order or target form confirms that morphing started."""
        if self._done:
            return True
        spec = _UPGRADE_SPECS.get(self.to)
        registry = getattr(self.ai, "structure_registry", None)
        if spec is None or registry is None:
            return False
        tag = registry.tag_for_id(self.structure_id)
        unit = self.ai.structures.find_by_tag(tag) if tag is not None else None
        if unit is None:
            return False
        return unit.type_id == spec[2] or townhall_morph_destination(unit) == self.to

    async def execute(self) -> bool:
        if self._done or self.failure_reason:
            return True

        spec = _UPGRADE_SPECS.get(self.to)
        if spec is None:
            self.failure_reason = f"unsupported_upgrade_to:{self.to}"
            return True
        from_type, ability, result_type = spec

        registry = getattr(self.ai, "structure_registry", None)
        if registry is None:
            self.failure_reason = "structure_registry_missing"
            return True
        tag = registry.tag_for_id(self.structure_id)
        if tag is None:
            self.failure_reason = f"unknown_structure:{self.structure_id}"
            return True

        unit = self.ai.structures.find_by_tag(tag)
        if unit is None:
            self.failure_reason = f"structure_gone:{self.structure_id}"
            return True

        # Already morphing / already the target type => action success.
        if self.has_observed_start():
            self._done = True
            return True
        if unit.type_id != from_type:
            label = "not_command_center" if from_type == UnitTypeId.COMMANDCENTER else "wrong_structure"
            self.failure_reason = f"{label}:{self.structure_id}"
            return True
        if not unit.is_ready:
            return False

        # Planetary needs Engineering Bay; Orbital needs Barracks.
        if self.to == "orbital_command" and self.ai.structures(UnitTypeId.BARRACKS).ready.amount <= 0:
            return False
        if (
            self.to == "planetary_fortress"
            and self.ai.structures(UnitTypeId.ENGINEERINGBAY).ready.amount <= 0
        ):
            return False
        if self.to == "lair" and self.ai.structures(UnitTypeId.SPAWNINGPOOL).ready.amount <= 0:
            return False
        if self.to == "hive" and self.ai.structures(UnitTypeId.INFESTATIONPIT).ready.amount <= 0:
            return False

        if tag in getattr(self.ai, "unit_tags_received_action", set()):
            return False
        if self.to in {"orbital_command", "planetary_fortress"} and unit.orders:
            return False
        if ability not in await self.ai.get_available_abilities(unit):
            return False
        unit(ability)
        # A queued client command may be rejected by SC2. Keep this demand alive
        # until a later observation exposes the morph order or the target form.
        return False


class ActCallMule(_ObservedAbilityAct):
    """Call down one MULE on a safe mineral-rich own base."""

    def __init__(self):
        super().__init__()
        self._done = False
        self.failure_reason: Optional[str] = None

    async def execute(self) -> bool:
        if self._done or self.failure_reason:
            return True
        observed = self._observe_cast()
        if observed is not None:
            return observed

        orbitals = available_orbitals(self.ai, _MULE_ENERGY)
        if not orbitals:
            return False

        target = self._solve_target()
        if target is None:
            self.failure_reason = "no_safe_mineral_target"
            return True

        for orbital in orbitals:
            return self._queue_cast(orbital, AbilityId.CALLDOWNMULE_CALLDOWNMULE, target, unit_types=(UnitTypeId.MULE,))
        return False

    def _solve_target(self):
        best = None
        best_score = -1.0
        zones = getattr(self.zone_manager, "expansion_zones", None) or []
        for fields in mule_mineral_lines(zones):
            remaining = 0.0
            for mineral in fields:
                remaining += float(getattr(mineral, "mineral_contents", 0) or 0)
            if remaining > best_score:
                best_score = remaining
                best = fields.random
        return best


class ActSupplyDrop(_ObservedAbilityAct):
    """Spend one Orbital's energy on one completed Supply Depot the platform chooses."""

    def __init__(self):
        super().__init__()
        self._done = False
        self.failure_reason: Optional[str] = None
        self.supply_granted = 0

    async def execute(self) -> bool:
        if self._done or self.failure_reason:
            return True
        observed = self._observe_cast()
        if observed is not None:
            if observed and self._done:
                from sc2bench_env.catalog.knowledge import food_provided
                self.supply_granted = int(food_provided("terran", "supply_depot"))
            return observed
        orbitals = available_orbitals(self.ai, _SUPPLY_DROP_ENERGY)
        if not orbitals:
            return False
        depots = supply_drop_targets(self.ai)
        if not depots:
            if pending_casts(self.ai, "supply_drop"):
                # A rejected cast may free the last reserved depot next frame.
                return False
            self.failure_reason = "no_legal_depot"
            return True
        orbital = max(orbitals, key=lambda unit: float(getattr(unit, "energy", 0) or 0))
        depot = min(depots, key=lambda unit: unit.distance_to(orbital))
        return self._queue_cast(orbital, AbilityId.SUPPLYDROP_SUPPLYDROP, depot, buff=BuffId.SUPPLYDROP)


def supply_drop_targets(ai):
    """A depot is reserved from the cast request until its buff or rejection is observed."""
    reserved = {cast["target"] for cast in pending_casts(ai, "supply_drop")}
    return [depot for depot in ai.structures.ready
            if depot.type_id in (UnitTypeId.SUPPLYDEPOT, UnitTypeId.SUPPLYDEPOTLOWERED)
            and depot.tag not in reserved and depot.health > 0
            and not _has_buff(depot, BuffId.SUPPLYDROP)]


def _has_buff(unit, buff) -> bool:
    return buff in (getattr(unit, "buffs", ()) or ())


def pending_casts(ai, *actions):
    """Read live acts so a second request sees reservations even in the same frame."""
    return [cast for task in getattr(ai, "_macro_tasks", ())
            if task.get("action") in actions and not task.get("_disabled")
            for cast in [getattr(task.get("_act"), "_pending_cast", None)] if cast]


def chrono_targets(ai):
    reserved = {cast["target"] for cast in pending_casts(ai, "chrono_boost")}
    return [building for building in ai.structures.ready
            # Attacking and restoring shields also populate native orders.
            if building.type_id not in {UnitTypeId.PYLON, UnitTypeId.ASSIMILATOR,
                                        UnitTypeId.PHOTONCANNON, UnitTypeId.SHIELDBATTERY}
            and getattr(building, "orders", None)
            and (building.type_id == UnitTypeId.NEXUS or getattr(building, "is_powered", True))
            and building.tag not in reserved
            and not _has_buff(building, BuffId.CHRONOBOOSTENERGYCOST)]


def available_queens(ai, energy):
    reserved = {cast["caster"] for cast in pending_casts(ai, "inject_larva", "spawn_creep_tumor")}
    return [queen for queen in ai.units(UnitTypeId.QUEEN).ready
            if queen.tag not in reserved and float(getattr(queen, "energy", 0) or 0) >= energy
            and unit_available_for_background(queen, ai, require_group0=False)]


def inject_targets(ai):
    reserved = {cast["target"] for cast in pending_casts(ai, "inject_larva")}
    return [hall for hall in ai.townhalls.ready
            if getattr(hall, "tag", None) not in reserved
            and not _has_buff(hall, BuffId.CONTAMINATED)
            and not _has_buff(hall, BuffId.QUEENSPAWNLARVATIMER)]


class ActChrono(_ObservedAbilityAct):
    """Spend one Nexus Chrono Boost on a structure the backend chooses."""

    def __init__(self):
        super().__init__()
        self._done = False
        self.failure_reason: Optional[str] = None
        self._target_checks = 0

    async def execute(self) -> bool:
        if self._done or self.failure_reason:
            return True
        observed = self._observe_cast()
        if observed is not None:
            return observed
        used = getattr(self.ai, "unit_tags_received_action", set())
        reserved = {cast["caster"] for cast in pending_casts(self.ai, "chrono_boost")}
        nexuses = [
            nexus for nexus in self.ai.structures(UnitTypeId.NEXUS).ready
            if nexus.tag not in used and nexus.tag not in reserved
            and float(getattr(nexus, "energy", 0) or 0) >= _CHRONO_ENERGY
        ]
        if not nexuses:
            return False
        target = self._target()
        if target is None:
            # Newly submitted production appears in native orders on a later frame.
            # Allow two observations when an order may be starting, even when
            # Chrono appears first in the submitted list.
            if self._target_checks < 2 and any(
                task.get("action") in {"train", "research"} and not task.get("_disabled")
                and not task.get("_execution_error") for task in getattr(self.ai, "_macro_tasks", ())
            ):
                self._target_checks += 1
                self.waiting_reason = "awaiting_chrono_target"
                return False
            self.failure_reason = "no_chrono_target"
            return True
        self.waiting_reason = None
        caster = min(nexuses, key=lambda nexus: nexus.distance_to(target))
        return self._queue_cast(caster, AbilityId.EFFECT_CHRONOBOOSTENERGYCOST, target, buff=BuffId.CHRONOBOOSTENERGYCOST)

    def _target(self):
        working = chrono_targets(self.ai)
        if not working:
            return None
        producing = [structure for structure in working if structure.type_id != UnitTypeId.NEXUS]
        return (producing or working)[0]


class ActInject(_ObservedAbilityAct):
    """Spend one Queen inject on a town hall that does not already have larva incoming."""

    def __init__(self):
        super().__init__()
        self._done = False
        self.failure_reason: Optional[str] = None
        self.waiting_reason = None
        self._retried_lost_order = False

    async def execute(self) -> bool:
        if self._done or self.failure_reason:
            return True
        pending = self._pending_cast
        observed = self._observe_cast()
        if (self.failure_reason == "cast_effect_not_observed" and pending
                and not self._retried_lost_order):
            # A cancelled approach can lose its order before reaching cast range.
            # Retry once only if the same Queen still has the energy and no order.
            caster = next((q for q in self.ai.units(UnitTypeId.QUEEN).ready
                           if q.tag == pending["caster"]), None)
            if caster is not None and not caster.orders and caster.energy >= pending["energy"]:
                self._retried_lost_order = True
                self.failure_reason = None
                return False
        if observed is not None:
            return observed
        self.waiting_reason = None
        queens = available_queens(self.ai, _INJECT_ENERGY)
        if not queens:
            self.waiting_reason = (
                "queen_unavailable" if list(self.ai.units(UnitTypeId.QUEEN).ready) else "prerequisite:queen"
            )
            return False
        halls = inject_targets(self.ai)
        if not halls:
            self.failure_reason = "no_inject_target"
            return True
        queen, hall = min(
            ((queen, hall) for queen in queens for hall in halls),
            key=lambda pair: pair[0].distance_to(pair[1]),
        )
        if len(queens) > 1 and getattr(self.ai, "all_enemy_units", None):
            queen = self._inject_caster(queen, hall, queens)
        return self._queue_cast(queen, AbilityId.EFFECT_INJECTLARVA, hall, buff=BuffId.QUEENSPAWNLARVATIMER)

    def _inject_caster(self, nearest, hall, queens):
        """Keep the selected hall. Avoid walking a Queen through a local fight."""
        from sc2pathlib import MapType
        from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon
        from sc2bench_env.backends.sharpy.zone_contents import is_currently_visible_enemy

        abilities = getattr(getattr(self.ai, "_game_data", None), "abilities", {})
        ability = abilities.get(AbilityId.EFFECT_INJECTLARVA.value)
        terrain = getattr(getattr(self, "pather", None), "map", None)
        if ability is None or terrain is None:
            return nearest
        cast_distance = nearest.radius + hall.radius + ability._proto.cast_range
        if nearest.distance_to(hall) <= cast_distance:
            return nearest

        threats = []
        for enemy in self.ai.all_enemy_units:
            if not is_currently_visible_enemy(enemy) or not enemy.is_ready:
                continue
            if enemy.type_id in self.unit_values.worker_types and not enemy.is_attacking:
                continue
            # Banelings use a contact attack absent from the native weapon list.
            if enemy.type_id != UnitTypeId.BANELING and not has_active_weapon(enemy):
                continue
            reach = self.unit_values.real_range(enemy, nearest)
            if reach > 0:
                threats.append((enemy, max(reach, self.unit_values.real_range(nearest, enemy))))
        if not any(nearest.distance_to(e) <= max(nearest.sight_range, reach) for e, reach in threats):
            return nearest

        # Only change casters if the nearest one's route enters weapon contact
        # and another ready caster has a clear route to the same cast range.
        for queen in sorted(queens, key=lambda q: q.distance_to(hall)):
            try:
                path, _ = terrain.find_path(
                    MapType.Ground, tuple(queen.position), tuple(hall.position),
                    distance_from_target=cast_distance,
                )
            except (ValueError, RuntimeError):
                return nearest
            if not path or hall.position.distance_to_point2(path[-1]) > cast_distance:
                if queen is nearest:
                    return nearest
                continue
            if not any((x - e.position.x)**2 + (y - e.position.y)**2 <= reach**2
                       for e, reach in threats for x, y in path):
                return queen
        return nearest


class ActSpawnCreepTumor(_ObservedAbilityAct):
    """Plant one creep tumor. A burrowed tumor spreads first; otherwise a Queen does."""

    def __init__(self):
        super().__init__()
        self._done = False
        self.failure_reason: Optional[str] = None
        self.waiting_reason = None
        self.energy_cost = _TUMOR_ENERGY
        self._prepared_at = None
        self._free_spreaders = []
        self._rejected_points = []

    async def prepare_cast(self):
        """Probe a free spread before the macro scheduler checks Queen energy."""
        now = float(self.ai.time)
        if self._prepared_at == now:
            return
        self._prepared_at = now
        self._free_spreaders = []
        used = getattr(self.ai, "unit_tags_received_action", set())
        for tumor in self.ai.structures(UnitTypeId.CREEPTUMORBURROWED).ready:
            if tumor.tag in used:
                continue
            abilities = await self.ai.get_available_abilities(tumor)
            if AbilityId.BUILD_CREEPTUMOR_TUMOR in abilities:
                point = await self._ahead(tumor.position, 8, AbilityId.BUILD_CREEPTUMOR_TUMOR, tumor.tag)
                if point is not None:
                    self._free_spreaders.append((tumor, point))
        self.energy_cost = 0 if self._free_spreaders else _TUMOR_ENERGY

    async def execute(self) -> bool:
        if self._done or self.failure_reason:
            return True
        pending = self._pending_cast
        if pending is not None and any(e.unit_tag == pending['caster']
                and e.ability_id == pending['ability'].value for e in self.ai.state.action_errors):
            self._rejected_points.append((pending['point'], float(self.ai.time) + 10))
        observed = self._observe_cast()
        if observed is not None:
            return observed
        self.waiting_reason = None
        used = getattr(self.ai, "unit_tags_received_action", set())
        await self.prepare_cast()
        for tumor, point in self._free_spreaders:
            if tumor.tag not in used:
                return self._queue_cast(tumor, AbilityId.BUILD_CREEPTUMOR_TUMOR, point, unit_types=(UnitTypeId.CREEPTUMOR, UnitTypeId.CREEPTUMORQUEEN, UnitTypeId.CREEPTUMORBURROWED))
        queens = available_queens(self.ai, _TUMOR_ENERGY)
        if not queens:
            self.waiting_reason = (
                "queen_unavailable" if list(self.ai.units(UnitTypeId.QUEEN).ready) else "prerequisite:queen"
            )
            return False
        queen = queens[0]
        point = await self._ahead(queen.position, 5, AbilityId.BUILD_CREEPTUMOR_QUEEN, queen.tag)
        if point is None:
            self.failure_reason = "no_tumor_location"
            return True
        return self._queue_cast(queen, AbilityId.BUILD_CREEPTUMOR_QUEEN, point, unit_types=(UnitTypeId.CREEPTUMOR, UnitTypeId.CREEPTUMORQUEEN, UnitTypeId.CREEPTUMORBURROWED))

    async def _ahead(self, origin, distance: float, ability, caster_tag=0):
        """A natively placeable creep point within this caster's range."""
        starts = list(getattr(self.ai, "enemy_start_locations", None) or [])
        goal = starts[0] if starts else origin
        candidates = [origin.towards(goal, step) for step in (distance, 3, 2)]
        for hall in getattr(self.ai, "townhalls", ()) or ():
            center = hall.position
            candidates.append(center.towards(goal, 4))
            candidates.append(center.towards(goal, 2))
        has_creep = getattr(self.ai, "has_creep", None)
        now = float(self.ai.time)
        self._rejected_points = [(p, expiry) for p, expiry in self._rejected_points if expiry > now]
        reserved = [a.target for a in getattr(self.ai, 'actions', ())
                    if a.ability in {AbilityId.BUILD_CREEPTUMOR_TUMOR, AbilityId.BUILD_CREEPTUMOR_QUEEN}
                    and isinstance(a.target, Point2)]
        seen, points = set(), []
        for point in candidates:
            center = Point2((floor(point.x)+.5, floor(point.y)+.5))
            nearby = sorted((center.offset((x,y)) for x in range(-2,3) for y in range(-2,3)),
                            key=lambda p:p.distance_to(point))
            for placement in nearby:
                if tuple(placement) in seen:
                    continue
                seen.add(tuple(placement))
                if origin.distance_to(placement) > 10 or (callable(has_creep) and not has_creep(placement)):
                    continue
                if any(placement.distance_to(old) < 1 for old in reserved):
                    continue
                if any(placement.distance_to(old) < 1 for old, _ in self._rejected_points):
                    continue
                points.append(placement)
        if not points:
            return None
        # AbilityData.id maps both specific casts to 3691, which the native
        # placement API rejects. Query the concrete Queen/tumor ability.
        from s2clientprotocol import query_pb2 as query_pb
        result = await self.ai.client._execute(query=query_pb.RequestQuery(
            placements=[query_pb.RequestQueryBuildingPlacement(ability_id=ability.value,
                target_pos=p.as_Point2D, placing_unit_tag=caster_tag) for p in points],
            ignore_resource_requirements=True))
        return next((p for p, row in zip(points, result.query.placements) if row.result == 1), None)


class ActScoutRoute(ActBase):
    """Send one worker along an ordered list of stable zone_ids."""

    def __init__(self, route: ScoutRoute):
        super().__init__()
        self._approach = ScoutApproach()
        self._automatic = route == "all"
        self._route_planned = not self._automatic
        self.route: List[str] = [] if self._automatic else [str(item) for item in route]
        self._index = 0
        self._scout_tag: Optional[int] = None
        self._done = False
        self.failure_reason: Optional[str] = None
        self.current_zone: Optional[str] = None

    def release_worker(self):
        from sharpy.managers.core.roles import UnitTask
        worker=self.ai.workers.find_by_tag(self._scout_tag) if self._scout_tag is not None else None
        if worker is not None and self.roles.unit_role(worker)==UnitTask.Scouting:
            self.roles.clear_task(worker)

    async def execute(self) -> bool:
        if self._done or self.failure_reason:
            self.release_worker()
            return True
        registry = getattr(self.ai, "zone_registry", None)
        if registry is None:
            self.failure_reason = "zone_registry_missing"
            return True

        if not self._route_planned:
            candidates = []
            for zone_id in registry.zone_ids:
                zone = registry.resolve_zone(self.zone_manager, zone_id)
                if zone is not None and getattr(zone, "is_ours", False):
                    continue
                center = zone.center_location if zone is not None else registry.center_for(zone_id)
                if center is None:
                    self.failure_reason = f"invalid_zone:{zone_id}"
                    return True
                visible = getattr(self.ai, "is_visible", lambda point: False)(Point2(center))
                candidates.append((zone_id, center, visible))
            self.route = order_expansions(
                candidates, self.ai.start_location,
                ground_distance=getattr(registry, "ground_distance", None),
            )
            self._route_planned = True
            if not self.route:
                self._done = True
                return True
        if not self.route:
            self.failure_reason = "empty_route"
            return True

        scout = None
        if self._scout_tag is not None:
            scout = self.ai.workers.find_by_tag(self._scout_tag)
            if scout is None:
                self.failure_reason = "scout_died"
                return True

        while self._index < len(self.route):
            zone_id = self.route[self._index]
            self.current_zone = zone_id
            zone = registry.resolve_zone(self.zone_manager, zone_id)
            target = None
            if zone is not None:
                target = zone.center_location
            else:
                center = registry.center_for(zone_id)
                if center is not None:
                    target = Point2(center)
            if target is None:
                self.failure_reason = f"invalid_zone:{zone_id}"
                self.release_worker()
                return True

            if scout is None:
                from sharpy.managers.core.roles import UnitTask
                used=getattr(self.ai,'unit_tags_received_action',set())
                workers = (self.ai.workers.gathering | self.ai.workers.idle).filter(
                    lambda w:w.tag not in used and self.roles.unit_role(w) in {UnitTask.Idle,UnitTask.Gathering})
                if not workers.exists:
                    return False
                scout = min(workers, key=lambda worker: worker.distance_to(target))
                self._scout_tag = scout.tag

            from sharpy.managers.core.roles import UnitTask
            self.roles.set_task(UnitTask.Scouting,scout)

            if getattr(scout, "sight_range", 0) > 0:
                if self._approach.observed(self.ai, scout, target):
                    self._index += 1
                    self._approach = ScoutApproach()
                    continue
                reason = await self._approach.move(self.ai, scout, target)
                if reason is None:
                    return False
                centers = [(name, registry.center_for(name)) for name in registry.zone_ids]
                nearest = min((pair for pair in centers if pair[1] is not None),
                              key=lambda pair: scout.distance_to(Point2(pair[1])), default=None)
                location = f" near {nearest[0]}" if nearest else ""
                self.failure_reason = f"{reason}{location} en route to {zone_id}"
                scout.move(self.ai.start_location)
                self.release_worker()
                return True

            if scout.distance_to(target) <= 6:
                self._index += 1
                continue
            from sc2bench_env.backends.sharpy.zerg_creep import is_creep_overlord, maintain_station_creep
            if is_creep_overlord(scout) and maintain_station_creep(self.ai, scout, False) == "toggled":
                return False
            scout.move(target)
            return False

        self._done = True
        self.current_zone = None
        if scout is not None and getattr(scout, "sight_range", 0) > 0:
            scout.move(self.ai.start_location)
        self.release_worker()
        return True


_GROUND_CARGO = frozenset({"marine", "marauder"})
_LOAD_RADIUS = 5.0
_UNLOAD_RADIUS = 4.0
_WITHDRAW_PICKUP_RADIUS = 12.0
# Arrival normally ends the lock. Allow for the cast delay and the next game step.
_RECALL_ARRIVAL_TIMEOUT = 5.0
_CARRIER_LOAD = {
    UnitTypeId.MEDIVAC: AbilityId.LOAD_MEDIVAC,
    UnitTypeId.WARPPRISM: AbilityId.LOAD_WARPPRISM,
    UnitTypeId.OVERLORDTRANSPORT: AbilityId.LOAD_OVERLORD,
}
_CARRIER_UNLOAD = {
    UnitTypeId.MEDIVAC: AbilityId.UNLOADALLAT_MEDIVAC,
    UnitTypeId.WARPPRISM: AbilityId.UNLOADALLAT_WARPPRISM,
    UnitTypeId.OVERLORDTRANSPORT: AbilityId.UNLOADALLAT_OVERLORD,
}
_ARRIVAL_RADIUS = 12.0

# Alternate forms keyed for combat evidence / Observation.forms.
_FORM_TYPE_KEYS = {
    UnitTypeId.WIDOWMINEBURROWED: "widow_mine_burrowed",
    UnitTypeId.LIBERATORAG: "liberator_ag",
    UnitTypeId.VIKINGASSAULT: "viking_assault",
    UnitTypeId.THORAP: "thor_ap",
    UnitTypeId.SIEGETANKSIEGED: "siege_tank_sieged",
    UnitTypeId.OBSERVERSIEGEMODE: "observer_sieged",
    UnitTypeId.WARPPRISMPHASING: "warp_prism_phasing",
    UnitTypeId.OVERSEERSIEGEMODE: "overseer_sieged",
    UnitTypeId.BANELINGBURROWED: "baneling_burrowed",
    UnitTypeId.ROACHBURROWED: "roach_burrowed",
    UnitTypeId.QUEENBURROWED: "queen_burrowed",
    UnitTypeId.INFESTORBURROWED: "infestor_burrowed",
    UnitTypeId.LURKERMPBURROWED: "lurker_burrowed",
    UnitTypeId.RAVAGERBURROWED: "ravager_burrowed",
    UnitTypeId.SWARMHOSTBURROWEDMP: "swarm_host_burrowed",
    UnitTypeId.ZERGLINGBURROWED: "zergling_burrowed",
    UnitTypeId.HYDRALISKBURROWED: "hydralisk_burrowed",
    UnitTypeId.ULTRALISKBURROWED: "ultralisk_burrowed",
}

_SKILL_ORDER_HINTS = (
    ("EMP", "ghost_emp"),
    ("GHOSTSNIPE", "ghost_snipe"),
    ("SNIPE", "ghost_snipe"),
    ("LOCKON", "cyclone_lock"),
    ("LOCK_ON", "cyclone_lock"),
    ("INTERFERENCEMATRIX", "raven_matrix"),
    ("RAVENSCRAMBLER", "raven_matrix"),
    ("ANTIARMOR", "raven_antiarmor"),
    ("SHREDDERMISSILE", "raven_antiarmor"),
    ("AUTOTURRET", "raven_turret_order"),
    ("BUILDAUTOTURRET", "raven_turret_order"),
    ("YAMATO", "bc_yamato"),
    ("TACTICALJUMP", "bc_jump"),
    ("EFFECT_BLINK", "stalker_blink"),
    ("GRAVITONBEAM_GRAVITONBEAM", "phoenix_beam"),
    ("FORCEFIELD_FORCEFIELD", "sentry_force_field"),
    ("GUARDIANSHIELD_GUARDIANSHIELD", "sentry_guardian_shield"),
    ("HALLUCINATION_", "sentry_hallucination"),
    ("PSISTORM_PSISTORM", "high_templar_storm"),
    ("FEEDBACK_FEEDBACK", "high_templar_feedback"),
    ("PURIFICATIONNOVA_PURIFICATIONNOVA", "disruptor_nova"),
    ("ORACLEREVELATION_", "oracle_revelation"),
    ("ORACLESTASISTRAP_", "oracle_stasis"),
    ("EFFECT_TIMEWARP", "mothership_time_warp"),
    ("EFFECT_MASSRECALL_MOTHERSHIP", "mothership_recall"),
    ("EFFECT_CORROSIVEBILE", "ravager_bile"),
    ("TRANSFUSION_TRANSFUSION", "queen_transfuse"),
    ("FUNGALGROWTH_FUNGALGROWTH", "infestor_fungal"),
    ("NEURALPARASITE_NEURALPARASITE", "infestor_neural"),
    ("EFFECT_SPAWNLOCUSTS", "swarm_host_locust"),
    ("SWARMHOSTSPAWNLOCUSTS", "swarm_host_locust"),
    ("PARASITICBOMB_PARASITICBOMB", "viper_parasitic_bomb"),
    ("BLINDINGCLOUD_BLINDINGCLOUD", "viper_blinding_cloud"),
    ("EFFECT_ABDUCT", "viper_abduct"),
    ("LOAD_OVERLORD", "overlord_load"),
    ("UNLOADALLAT_OVERLORD", "overlord_unload"),
    ("LOAD_WARPPRISM", "warp_prism_load"),
    ("UNLOADALLAT_WARPPRISM", "warp_prism_unload"),
    ("MORPH_WARPPRISMPHASINGMODE", "warp_prism_phasing"),
    ("MORPH_SURVEILLANCEMODE", "observer_sieged"),
    ("MORPH_OVERSIGHTMODE", "overseer_sieged"),
    ("BURROWDOWN_ROACH", "roach_burrowed"),
    ("BURROWDOWN_BANELING", "baneling_burrowed"),
    ("BURROWDOWN_INFESTOR", "infestor_burrowed"),
    ("BURROWDOWN_LURKER", "lurker_burrowed"),
    ("BURROWDOWN_RAVAGER", "ravager_burrowed"),
    ("BURROWDOWN_QUEEN", "queen_burrowed"),
    ("BURROWDOWN_SWARMHOST", "swarm_host_burrowed"),
    ("BURROWDOWN_ZERGLING", "zergling_burrowed"),
    ("BURROWDOWN_HYDRALISK", "hydralisk_burrowed"),
    ("BURROWDOWN_ULTRALISK", "ultralisk_burrowed"),
    ("VIPERCONSUME", "viper_consume"),
    ("SUPPLYDROP_SUPPLYDROP", "supply_drop"),
    ("EFFECT_MASSRECALL_NEXUS", "nexus_recall"),
    ("BEHAVIOR_GENERATECREEPON", "generate_creep_on"),
    ("BEHAVIOR_GENERATECREEPOFF", "generate_creep_off"),
)


class ActCombatMission(ActBase):
    """Bind home army and execute attack/defend with backend transport micro.

    Stim / Tank / heal come from MicroRules. Banshee cloak is platform micro.
    Transport is a local execution decision, not an Agent-selected style.
    Passengers stay mission-owned and count toward alive composition.
    A losing fight does not end the mission; the Agent orders retreat.
    """

    def __init__(self, style: str, zone_id: str, units: Mapping[str, int]):
        super().__init__()
        from sc2bench_env.backends.sharpy.clear_search import ClearMapSearch

        self.clear_search = ClearMapSearch()
        self.style = str(style)
        self.zone_id = str(zone_id)
        self.units = {str(name): int(count) for name, count in dict(units or {}).items()}
        self._tags: List[int] = []
        self._joining_tags = set()
        self._defense_loans = set()
        self._regrouping_counts = {}
        self._bound = False
        self.end_reason: Optional[str] = None
        self.failure_reason: Optional[str] = None
        self.alive_counts: Dict[str, int] = dict(self.units)
        self.phase: str = "fight"
        self._micro_rules = None
        self._micro_started = False
        self._hold_point: Optional[Point2] = None
        self._march_history = {}
        self._ramp_key = None
        self._ramp_deadline = 0.0
        self._ranged_spacing = None
        self._load_started_at: Optional[float] = None
        self._unload_started_at: Optional[float] = None
        self._landing_sites: Dict[int, Point2] = {}
        self._last_unload: Dict[int, Point2] = {}
        self._unload_retries: Dict[int, List[tuple[Point2, float]]] = {}
        self.cloaked_counts: Dict[str, int] = {}
        self.form_counts: Dict[str, int] = {}
        self.skill_evidence: Dict[str, int] = {}
        self.peak_loaded_units: int = 0
        self.drop_unloaded: bool = False
        self.loaded_counts: Dict[str, int] = {}
        self.transport_activity = "support"
        self._transport_attempted = False
        self._require_full_transport = False
        self._unload_here = False
        self._target_clear_since: Optional[float] = None
        self._holding_since: Optional[float] = None
        self._return_reason = "withdrawn"
        self._command_revision = -1
        self.withdraw_arrival = None
        self._withdraw_edge = None
        self._membership_revision = 0
        self.merge_transferred_counts: Dict[str, int] = {}
        self.membership_error: Optional[str] = None
        self.retreat_method = "move"
        self.recall_status = None
        self.recall_failure = None
        self.recall_report = None
        self._recalled_tags = set()
        self._recall_home = None
        self._recall_cast_at = None
        self.creep_generating = 0
        self._creep_locked = set()
        self._external_pending_counts: Dict[str, int] = {}
        self._outgoing_pending_counts: Dict[str, int] = {}

    def update_order(self, style: str, zone_id: str, withdrawing: bool, revision: int,
                     retreat_method: str = "move", recall_status: Optional[str] = None) -> None:
        """Change intent without rebinding members or erasing cargo ownership."""
        if revision == self._command_revision:
            return
        self._march_history.clear()
        self.withdraw_arrival = None
        self._withdraw_edge = None
        if self.recall_status is not None:
            self._recall_cast_at = None
            self._recalled_tags.clear()
            self.recall_status = self.recall_failure = self.recall_report = None
        if retreat_method == "recall" and recall_status == "pending" and not withdrawing:
            self._command_revision = revision
            self.retreat_method = "recall"
            self.recall_status = "pending"
            self.recall_report = {"status": "pending", "command_revision": revision}
            return
        self._command_revision = revision
        self.retreat_method = retreat_method
        rules = getattr(self, "_micro_rules", None)
        if rules is not None:
            rules.support_ground_expected = False
            rules.escorting_attack = False
        if style != self.style or zone_id != self.zone_id:
            self.clear_search.pause()
        self.style, self.zone_id = style, zone_id
        self._hold_point = None
        self.failure_reason = None
        self._transport_attempted = False
        self._require_full_transport = False
        self._unload_here = False
        self._load_started_at = None
        self._unload_started_at = None
        self._target_clear_since = None
        self._holding_since = None
        self._return_reason = "withdrawn"
        self.transport_activity = "withdrawal" if withdrawing else "support"
        if withdrawing:
            self.phase = "withdrawing"
        elif self._bound:
            # Loaded survivors must unload at the new target, not be rebound.
            has_cargo = any(unit.tag in self._tags and getattr(unit, "cargo_used", 0)
                            for unit in self.ai.units)
            self.phase = "transit" if has_cargo else "fight"
            self._transport_attempted = has_cargo

    async def start(self, knowledge):
        await super().start(knowledge)
        from sc2bench_env.backends.sharpy.micro import build_combat_micro_rules

        formation = getattr(getattr(self.ai, "bridge", None), "terran_formation", "legacy")
        self._micro_rules = build_combat_micro_rules(terran_formation=formation)
        await self._micro_rules.start(knowledge)
        self._micro_started = True

    def _transport_contact(self, free_units) -> bool:
        from sc2bench_env.backends.sharpy.combat_styles import TRANSPORT_CONTACT_RADIUS
        return any(self._is_visible_enemy(enemy)
                   and any(enemy.distance_to(unit) <= TRANSPORT_CONTACT_RADIUS
                           and self._can_hit(enemy, unit) for unit in free_units)
                   for enemy in list(self.ai.enemy_units) + list(self.ai.enemy_structures))

    def _mission_carriers(self, free_units):
        types = set(_CARRIER_LOAD) | {UnitTypeId.WARPPRISMPHASING}
        return free_units.filter(lambda unit: unit.type_id in types)

    def _transport_load_plan(self, carriers, passengers):
        """Reserve actual seats largest-first, using the same plan when loading."""
        capacity = {unit.tag: max(0, int(unit.cargo_max) - int(unit.cargo_used))
                    for unit in carriers}
        assignments = []
        complete = True
        for unit in sorted(passengers, key=lambda unit: (-int(unit.cargo_size), unit.tag)):
            size = int(unit.cargo_size)
            available = [carrier for carrier in carriers if capacity[carrier.tag] >= size]
            if not available:
                complete = False
                continue
            carrier = min(available, key=lambda carrier: (
                capacity[carrier.tag] - size, carrier.distance_to(unit), carrier.tag))
            capacity[carrier.tag] -= size
            assignments.append((unit, carrier))
        return assignments, complete

    def _all_ground_transportable(self, free_units) -> bool:
        return all(self._is_passenger(unit) for unit in free_units
                   if not unit.is_flying and not unit.is_structure
                   and unit.type_id not in _CARRIER_LOAD
                   and unit.type_id != UnitTypeId.WARPPRISMPHASING)

    def _maybe_start_transport(self, free_units, target: Point2) -> bool:
        from sc2bench_env.backends.sharpy.combat_styles import TRANSPORT_MIN_TRAVEL
        if self._transport_attempted or self.phase != "fight" or self._transport_contact(free_units):
            return False
        carriers = self._mission_carriers(free_units)
        passengers = free_units.filter(self._is_passenger)
        if not carriers or not passengers or passengers.center.distance_to(target) <= TRANSPORT_MIN_TRAVEL:
            return False
        # A normal army order must not silently airlift only its first few units.
        if not self._all_ground_transportable(free_units):
            return False
        _assignments, complete = self._transport_load_plan(carriers, passengers)
        if not complete:
            return False
        self._transport_attempted = True
        self._require_full_transport = True
        self._load_started_at = None
        self.phase = "load"
        return True

    def _reserved_tags(self) -> set:
        reserved = getattr(self.ai, "bench_combat_tags", None)
        if reserved is None:
            reserved = set()
            self.ai.bench_combat_tags = reserved
        return reserved

    def _resolve_zone(self):
        registry = getattr(self.ai, "zone_registry", None)
        if registry is None:
            return None, None
        zone = registry.resolve_zone(self.zone_manager, self.zone_id)
        return registry, zone

    def _resolve_target(self) -> Optional[Point2]:
        registry, zone = self._resolve_zone()
        if zone is not None:
            center = zone.center_location
        elif registry is not None:
            center = registry.center_for(self.zone_id)
            center = Point2(center) if center is not None else None
        else:
            center = None
        if center is None:
            return None

        if self.style == "defend":
            # The ramp station may lie outside the requested retreat zone.
            if self.phase == "withdrawing" and self.retreat_method == "zone":
                return center
            self._hold_point = self._defend_station(zone, center)
            return self._hold_point
        return center

    @staticmethod
    def _zone_has_own_base(zone) -> bool:
        if zone is None:
            return False
        townhall = getattr(zone, "our_townhall", None)
        return (townhall is not None
                and bool(getattr(townhall, "is_ready", True))
                and not bool(getattr(townhall, "is_flying", False)))

    def _gather_point(self, zone, center: Point2) -> Point2:
        gather = getattr(zone, "gather_point", None) if zone is not None else None
        return gather if gather is not None else center

    def _base_is_being_built_here(self, zone, center: Point2) -> bool:
        townhall = getattr(zone, "our_townhall", None) if zone is not None else None
        return (townhall is not None and not bool(getattr(townhall,"is_ready",True))
                and not bool(getattr(townhall,"is_flying",False)))

    def _defend_station(self, zone, center: Point2) -> Point2:
        """Own bases use their plateau; other zones leave the townhall site free."""
        if self._zone_has_own_base(zone) or self._base_is_being_built_here(zone, center):
            from sc2bench_env.backends.sharpy.holding import stable_ramp_station
            station = stable_ramp_station(self.ai, zone, center)
            if station is not None:
                return station
            return self._gather_point(zone, center)
        from sc2bench_env.backends.sharpy.holding import expansion_station
        return expansion_station(self.ai, center)

    def _defend_target(self, zone_center: Point2, zone) -> Point2:
        # Defense holds a stable safe point. Enemy movement must never rewrite
        # the objective and lure defenders across the map. The local hold rule handles
        # firing at units in range without pursuing them or attacking structures.
        return self._defend_station(zone, zone_center)

    def _configure_micro_boundary(self, zone) -> None:
        if self._micro_rules is None:
            return
        from sc2bench_env.backends.sharpy.combat_styles import defend_leash_radius
        self._micro_rules.boundary = None
        self._micro_rules.return_point = None
        self._micro_rules.hold_position = False
        self._micro_rules.compact_station = False
        self._micro_rules.station_before_deploy = False
        self._micro_rules.reserved_base_center = None
        self._micro_rules.withdrawing = self.phase == "withdrawing"
        if self._micro_rules.withdrawing:
            return
        if self.style == "defend":
            registry, _ = self._resolve_zone()
            center = zone.center_location if zone is not None else Point2(registry.center_for(self.zone_id))
            radius = float(getattr(zone, "radius", 15.0) or 15.0)
            leash = defend_leash_radius(radius)
            self._micro_rules.boundary = lambda position: position.distance_to(center) <= leash
            station = self._defend_station(zone, center)
            self._micro_rules.return_point = (station if station.distance_to(center) <= leash else center)
            self._micro_rules.hold_position = True
            self._micro_rules.reserved_base_center = center
            if self._zone_has_own_base(zone) or self._base_is_being_built_here(zone, center):
                self._micro_rules.station_before_deploy = True
                self._micro_rules.compact_station = True
                from sc2bench_env.backends.sharpy.holding import ramp_slots, high_ground_side
                slots = [p for p in ramp_slots(self.ai,zone,center) if p.distance_to(center)<=leash]
                if slots:
                    self._micro_rules.boundary = lambda position: position.distance_to(center)<=leash and high_ground_side(self.ai,zone,center,position)

    @staticmethod
    def _is_visible_enemy(enemy) -> bool:
        return (bool(getattr(enemy, "is_visible", False))
                and not getattr(enemy, "is_snapshot", False)
                and not getattr(enemy, "is_memory", False)
                and not getattr(enemy, "is_hallucination", False)
                and bool(getattr(enemy, "is_ready", True)))

    def _can_hit(self, attacker, target) -> bool:
        from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon

        # Sharpy real_range handles flying targets, radii and unit-specific ranges.
        # Its spell-range overrides do not imply an active weapon.
        return has_active_weapon(attacker) and self.unit_values.real_range(attacker, target) > 0

    def _clear_weapon_range(self, unit, target) -> float:
        """Include weapon forms the existing micro can select while travelling."""
        reach = float(self.unit_values.real_range(unit, target)) if self._can_hit(unit, target) else 0.0
        name = self._platform_name(unit.type_id)
        data = getattr(getattr(self.ai, "_game_data", None), "units", {})
        if name is not None:
            for form in self._own_adapter().combat_forms(name):
                if form == unit.type_id:
                    continue
                row = data.get(form.value)
                for weapon in getattr(getattr(row, "_proto", None), "weapons", ()):
                    if weapon.type in ({2, 3} if target.is_flying else {1, 3}) and weapon.damage > 0:
                        reach = max(reach, float(weapon.range) + float(getattr(unit, "radius", 0))
                                    + float(getattr(target, "radius", 0)))
        return reach

    def _is_passenger(self, unit) -> bool:
        if getattr(unit, "is_flying", False) or getattr(unit, "is_structure", False):
            return False
        if unit.type_id in _CARRIER_LOAD or unit.type_id == UnitTypeId.WARPPRISMPHASING:
            return False
        return int(getattr(unit, "cargo_size", 0) or 0) > 0

    def _release_members(self, units) -> bool:
        from sc2.units import Units
        from sharpy.managers.core.roles import UnitTask

        tags = {int(unit.tag) for unit in units}
        emergency = getattr(self.ai, "bench_emergency_defense_tags", set())
        released = [unit for unit in units if unit.tag not in emergency]
        if released:
            self.roles.set_tasks(UnitTask.Idle, Units(released, self.ai))
            getattr(self.ai, "bench_group0_tags", set()).update(unit.tag for unit in released)
        reserved = self._reserved_tags()
        for tag in tags:
            reserved.discard(tag)
        self._tags = [tag for tag in self._tags if int(tag) not in tags]
        self._recalled_tags -= tags
        if not self._tags:
            self.end_reason = "recalled"
            return True
        return False

    def _fail_recall(self, reason) -> None:
        # Never turn a failed cast into a failure of the whole group.
        self._recall_cast_at = None
        self._recalled_tags.clear()
        self.recall_status = "failed"
        self.recall_failure = reason
        self.recall_report.pop("waiting_for", None)
        self.recall_report.update(status="failed", failure=reason, recalled=[],
                                  withdrawing=self.phase == "withdrawing", not_recalled=list(self._tags))

    def _attempt_recall(self, free) -> None:
        from sc2bench_env.backends.sharpy.protoss_recall import (
            RECALL_ABILITY, recall_target, recall_energy_cost, select_main_nexus, split_by_radius,
        )

        report = self.recall_report
        report.pop("waiting_for", None)
        if not free:
            report["waiting_for"] = "members"
            return
        # Explicit Recall extracts units under fire. Only the Nexus has to be
        # ready to cast. Until it submits, the group keeps its combat control.
        structures = self.ai.structures(UnitTypeId.NEXUS)
        nexus, reason = select_main_nexus(list(structures), self.ai.start_location)
        if nexus is None:
            self._fail_recall(reason)
            return
        cost = recall_energy_cost(getattr(self.ai, "_game_data", None))
        before = float(getattr(nexus, "energy", 0) or 0)
        report.update(energy_before=before, energy_cost=cost)
        if before < cost:
            self._fail_recall("nexus_energy")
            return
        if nexus.tag in getattr(self.ai, "unit_tags_received_action", ()):
            report["waiting_for"] = "nexus_busy"
            return
        # A unit already at the Nexus cannot serve as arrival evidence.
        members = [u for u in free if not u.is_structure and u.distance_to(nexus.position) > 8]
        if not members:
            self._fail_recall("no_members_away_from_nexus")
            return
        eligible = {u.tag for u in members}
        protected = [u for u in self.ai.units if u.tag not in eligible]
        center = recall_target(members, protected)
        if center is None:
            report["waiting_for"] = "clear_recall_area"
            return
        inside, _ = split_by_radius(members, center)
        if not inside or not nexus(RECALL_ABILITY, center):
            self._fail_recall("ability_unavailable")
            return
        # BurnySC2 only queued the command. The next frames can still reject it.
        self.recall_status = "cast"
        self._recalled_tags = {int(unit.tag) for unit in inside}
        self._recall_home = nexus.position
        self._recall_cast_at = float(getattr(self.ai, "time", 0) or 0)
        report.update(status="submitted", caster=nexus.tag, recalled=[])
        # Outside members walk immediately. A later rejection or timeout
        # releases the locked members to join the same withdrawal.
        self.phase = "withdrawing"

    def _observe_recall(self, owned_free) -> bool:
        from sc2bench_env.backends.sharpy.protoss_recall import RECALL_ABILITY

        report = self.recall_report
        errors = getattr(getattr(self.ai, "state", None), "action_errors", ())
        for error in errors:
            if error.unit_tag == report["caster"] and error.ability_id in {
                    RECALL_ABILITY.value, AbilityId.EFFECT_MASSRECALL.value}:
                try:
                    reason = ActionResult(error.result).name
                except ValueError:
                    reason = f"action_result_{error.result}"
                self._fail_recall(reason)
                return False
        self._recalled_tags.intersection_update(self._tags)
        # SC2 can lock a unit just outside the estimated radius. A defense
        # move rejection is unrelated, but defense can take over on arrival.
        locked = {e.unit_tag for e in errors if e.ability_id == AbilityId.MOVE_MOVE.value
                  and e.result == ActionResult.YouCantIssueCommandsToThatUnit.value}
        if locked:
            self._recalled_tags.update(u.tag for u in self._mission_control_units(owned_free)
                                       if u.tag in locked)
        arrived = [u for u in owned_free if u.tag in self._recalled_tags
                   and u.distance_to(self._recall_home) <= 8]
        if arrived:
            report["recalled"] = sorted(report["recalled"] + [u.tag for u in arrived])
            self._release_members(arrived)
        if not self._recalled_tags or float(self.ai.time) - self._recall_cast_at >= _RECALL_ARRIVAL_TIMEOUT:
            if not report["recalled"]:
                self._fail_recall("arrival_unconfirmed")
            else:
                self._recalled_tags.clear()
                self._recall_cast_at = None
                self.recall_status = "confirmed"
                report.update(status="confirmed", not_recalled=list(self._tags))
        return bool(arrived)

    def _sync_overlord_creep(self, units, target, hold_group: bool) -> None:
        from sc2bench_env.backends.sharpy.zerg_creep import is_creep_overlord, maintain_station_creep

        point = self._hold_point or target
        locked = set()
        generating = 0
        creep_tags = getattr(self.ai, "bench_creep_tags", set())
        for unit in units:
            if not is_creep_overlord(unit):
                continue
            stationary = (
                hold_group and point is not None and unit.distance_to(point) <= 6
                and int(getattr(unit, "cargo_used", 0) or 0) == 0
            )
            if maintain_station_creep(self.ai, unit, stationary) in {"holding", "toggled"}:
                locked.add(unit.tag)
            if int(unit.tag) in getattr(self.ai, "bench_creep_tags", creep_tags):
                generating += 1
        self._creep_locked = locked
        self.creep_generating = generating

    def _withdraw_edge_arrived(self, units, home, positions):
        """A grounded straggler can be touching the arrival circle while wedged in traffic."""
        from sc2bench_env.backends.sharpy.combat_styles import MARCH_STALL_SECONDS, PROVISIONAL_WITHDRAW_ARRIVAL

        previous = self._withdraw_edge
        self._withdraw_edge = None
        if len(units) < 2 or self._creep_locked or self._recalled_tags:
            return False
        edge = None
        for unit in units:
            if positions.get(unit.tag) != self.zone_id or getattr(unit, "cargo_used", 0):
                return False
            gap = unit.distance_to(home) - PROVISIONAL_WITHDRAW_ARRIVAL
            if gap <= 0:
                continue
            if (edge is not None or unit.is_flying or not unit.is_ready
                    or getattr(unit, "is_burrowed", False) or unit.type_id == UnitTypeId.SIEGETANKSIEGED
                    or gap > getattr(unit, "radius", 0)):
                return False
            edge = unit
        if edge is None or self._army_in_contact(units):
            return False
        now = self.ai.time
        if previous is None or previous[0] != edge.tag or edge.distance_to(previous[1]) > edge.radius:
            self._withdraw_edge = (edge.tag, edge.position, now)
            return False
        self._withdraw_edge = previous
        return now - previous[2] >= MARCH_STALL_SECONDS

    def _run_withdraw(self, free_units, destination=None) -> bool:
        from sc2bench_env.backends.sharpy.combat_styles import PROVISIONAL_WITHDRAW_ARRIVAL
        from sharpy.interfaces.combat_manager import MoveType

        home = destination if destination is not None else self._home_point()
        self._sync_overlord_creep(free_units, home, False)
        pending_arrival = any(int(unit.tag) in self._recalled_tags for unit in free_units)
        free_units = [unit for unit in free_units if unit.tag not in self._creep_locked and int(unit.tag) not in self._recalled_tags]
        if not free_units:
            self._withdraw_edge = None
            return False
        self.transport_activity = "withdrawal"
        self._configure_micro_boundary(None)
        # Adjacent base radii can overlap on opposite sides of a ramp. For
        # targeted retreats, use the same membership that the player sees.
        registry = getattr(self.ai, "zone_registry", None)
        positions = getattr(registry, "own_zones", {}) if destination is not None else {}
        arrived = all(unit.distance_to(home) <= PROVISIONAL_WITHDRAW_ARRIVAL
                      and positions.get(unit.tag, self.zone_id) == self.zone_id for unit in free_units)
        if (not arrived and destination is not None and self.retreat_method == "zone"
                and getattr(getattr(self.ai, "bridge", None), "companions", None)):
            arrived = self._withdraw_edge_arrived(free_units, home, positions)
        if arrived:
            self._withdraw_edge = None
            # Do not release still-loaded infantry as inaccessible "free" units.
            loaded = [
                unit for unit in free_units
                if unit.type_id in _CARRIER_UNLOAD and int(getattr(unit, "cargo_used", 0) or 0) > 0
            ]
            if loaded:
                self.transport_activity = "unload"
                for carrier in loaded:
                    avoid = self._rejected_unload_sites(carrier)
                    point = self._unload_point(carrier.position, avoid)
                    if point is not None and point.distance_to(home) > PROVISIONAL_WITHDRAW_ARRIVAL:
                        point = None
                    if point is None:
                        # Arrival allows a wider radius than the local unload
                        # search. A carrier can be "home" while still above a
                        # cliff; move toward legal home ground instead of
                        # waiting forever without issuing any command.
                        point = self._unload_point(home, avoid)
                    if point is None:
                        carrier.move(home)
                        continue
                    if carrier.distance_to(point) > 1:
                        carrier.move(point)
                    else:
                        self._issue_unload(carrier, point)
                return False
            if pending_arrival:
                return False
            if destination is not None:
                # Keep ownership, including unloaded passengers. Resume the zone hold next tick.
                self.withdraw_arrival = self._command_revision
                self.phase = "fight"
                self.transport_activity = "support"
                self._transport_attempted = True
                return False
            return self._release(self._return_reason)
        # Pick up troops that are still with the carrier. Do not fly back for
        # units already outside the local group.
        controlled = set()
        passengers = [unit for unit in free_units if self._is_passenger(unit)]
        carriers = [
            unit for unit in free_units
            if unit.type_id in _CARRIER_LOAD or unit.type_id == UnitTypeId.WARPPRISMPHASING
        ]
        for carrier in carriers:
            if carrier.distance_to(home) <= PROVISIONAL_WITHDRAW_ARRIVAL:
                continue
            if carrier.type_id == UnitTypeId.WARPPRISMPHASING:
                carrier(AbilityId.MORPH_WARPPRISMTRANSPORTMODE, None)
                controlled.add(carrier.tag)
                continue
            space = max(0, int(getattr(carrier, "cargo_max", 0) or 0) - int(getattr(carrier, "cargo_used", 0) or 0))
            choices = [
                unit for unit in passengers
                if unit.tag not in controlled
                and int(getattr(unit, "cargo_size", 0) or 0) <= space
                and carrier.distance_to(unit) <= _WITHDRAW_PICKUP_RADIUS
                and unit.distance_to(home) > PROVISIONAL_WITHDRAW_ARRIVAL
            ]
            if not choices:
                continue
            unit = min(choices, key=lambda unit: (
                getattr(unit, "health_percentage", 1), carrier.distance_to(unit), unit.tag,
            ))
            controlled.add(carrier.tag)
            if carrier.distance_to(unit) <= _LOAD_RADIUS:
                carrier(_CARRIER_LOAD[carrier.type_id], unit)
                controlled.add(unit.tag)
            else:
                carrier.move(unit.position)
        for unit in free_units:
            if unit.tag in controlled:
                continue
            self.combat.add_unit(unit)
        if controlled:
            self.transport_activity = "pickup"
        rules = self._micro_rules if self._micro_started else None
        if any(unit.tag not in controlled for unit in free_units):
            self.combat.execute(home, MoveType.DefensiveRetreat, rules)
        return False

    def _home_point(self) -> Point2:
        gather = getattr(self.ai, "bench_home_gather", None)
        if gather is not None and callable(getattr(gather, "home_point", None)):
            point = gather.home_point()
            if point is not None:
                return point
        return self.ai.start_location

    @staticmethod
    def _arrived_attack_radius(units, zone, target):
        if not units:
            return 0
        radius = max(_ARRIVAL_RADIUS, float(getattr(zone, "radius", 15.0) or 15.0))
        center = Point2((sum(u.position.x for u in units) / len(units),
                         sum(u.position.y for u in units) / len(units)))
        return radius if center.distance_to(target) <= radius else 0

    def _local_attack_point(self, units, zone, target):
        """Close the last gap to a visible contact inside the attack objective."""
        if self.style != "attack" or self.phase != "fight" or zone is None:
            return target
        from sharpy.combat.attack_targets import invalid_target

        # Keep the march and its formation intact until the group arrives.
        radius = self._arrived_attack_radius(units, zone, target)
        if not radius or any(getattr(u, "weapon_cooldown", 0) > 0 for u in units):
            return target
        contacts = [enemy for enemy in self.ai.enemy_units
                    if self._is_visible_enemy(enemy) and not invalid_target(self.ai, enemy)
                    and enemy.distance_to(target) <= radius]
        for enemy in sorted(contacts, key=lambda e: e.distance_to(target)):
            for unit in units:
                if unit.distance_to(target) > radius or not self._can_hit(unit, enemy):
                    continue
                # Aim the attack-move, never replace the combat manager's
                # choice of target, local firing position or spell.
                return enemy.position
        return target

    def _target_confirmed_clear(self, free_units, zone, target: Point2) -> bool:
        """Confirm an attack objective is clear before holding it as defend."""
        from sc2bench_env.backends.sharpy.combat_styles import TARGET_CLEAR_CONFIRM_SECONDS

        if self.style != "attack" or self.phase != "fight" or zone is None or not free_units.exists:
            self._target_clear_since = None
            return False
        radius = self._arrived_attack_radius(free_units, zone, target)
        if not radius:
            self._target_clear_since = None
            return False
        is_visible = getattr(self.ai, "is_visible", None)
        if not callable(is_visible) or not is_visible(target):
            self._target_clear_since = None
            return False
        enemies = list(self.ai.enemy_units) + list(self.ai.enemy_structures)
        if any(self._is_visible_enemy(enemy) and enemy.distance_to(target) <= radius
               for enemy in enemies):
            self._target_clear_since = None
            return False
        now = float(self.ai.time)
        if self._target_clear_since is None:
            self._target_clear_since = now
            return False
        return now - self._target_clear_since >= TARGET_CLEAR_CONFIRM_SECONDS

    def _hold_cleared_objective(self) -> None:
        """Stay on the cleared zone as defend until a new order or retreat."""
        if self._holding_since is None:
            self._holding_since = float(getattr(self.ai, "time", 0) or 0)
        self.style = "defend"
        self.phase = "fight"
        self._target_clear_since = None
        self._return_reason = "withdrawn"

    def _own_adapter(self):
        adapter = getattr(self.ai, "adapter", None)
        if adapter is not None and hasattr(adapter, "train_unit_type"):
            return adapter
        from sc2bench_env.backends.sharpy.races.terran import TerranAdapter

        return TerranAdapter()

    def _unit_type_map(self) -> Dict[str, UnitTypeId]:
        adapter = self._own_adapter()
        mapping: Dict[str, UnitTypeId] = {}
        for name in self.units:
            unit_type = adapter.train_unit_type(name)
            if unit_type is not None:
                mapping[name] = unit_type
        return mapping

    def _platform_name(self, unit_type: UnitTypeId) -> Optional[str]:
        return self._own_adapter().normalize_unit_name(unit_type.name)

    def _select_group0_units(self, requested: Mapping[str, int]) -> tuple[List[int], Optional[str]]:
        """Select a complete reinforcement set without changing ownership."""
        from sc2bench_env.backends.sharpy.combat_styles import available_for_mission

        adapter = self._own_adapter()
        reserved = self._reserved_tags()
        blocked = set(reserved)
        blocked.update(getattr(self.ai, "bench_morph_tags", set()) or ())
        selected: List[int] = []
        for name, need in requested.items():
            unit_type = adapter.train_unit_type(name)
            if unit_type is None:
                return [], f"unsupported_unit:{name}"
            candidates = []
            for type_id in adapter.combat_forms(name):
                for unit in self.ai.units(type_id).ready:
                    if unit.tag in blocked or unit.is_structure:
                        continue
                    candidates.append(unit)
            group0 = getattr(self.ai, "bench_group0_tags", None)
            excluded = set(self._own_adapter().home_gather_excluded())
            pool = [
                unit for unit in candidates
                if available_for_mission(unit, self.roles, blocked)
                and (group0 is None or unit.tag in group0 or name in excluded)
            ]
            if len(pool) < int(need):
                return [], (
                    f"insufficient_units:{name}:requested={int(need)}:"
                    f"available={len(pool)}:missing={int(need) - len(pool)}"
                )
            pool.sort(key=lambda unit: unit.tag)
            chosen = [unit.tag for unit in pool[:int(need)]]
            selected.extend(chosen)
            blocked.update(chosen)
        return selected, None

    def sync_membership(
        self, desired: Mapping[str, int], revision: int,
        external_pending: Optional[Mapping[str, int]] = None,
        outgoing_pending: Optional[Mapping[str, int]] = None,
    ) -> None:
        """Bind only newly requested group_0 units; never replace casualties."""
        self._external_pending_counts = {
            str(name): max(0, int(count))
            for name, count in dict(external_pending or {}).items()
            if int(count) > 0
        }
        self._outgoing_pending_counts = {
            str(name): max(0, int(count))
            for name, count in dict(outgoing_pending or {}).items()
            if int(count) > 0
        }
        if revision == self._membership_revision:
            return
        desired_counts = {str(name): int(count) for name, count in desired.items()}
        if not self._bound:
            self.units = desired_counts
            self._membership_revision = revision
            return
        local_binding = self._local_binding_counts(desired_counts)
        additions = {
            name: max(
                0,
                count - int(self.units.get(name, 0))
            )
            for name, count in local_binding.items()
            if count > int(self.units.get(name, 0))
        }
        additions = {name: count for name, count in additions.items() if count > 0}
        selected, error = self._select_group0_units(additions)
        if error:
            self.membership_error = error
            return
        self._joining_tags.update(selected)
        self._tags.extend(tag for tag in selected if tag not in self._tags)
        self._reserved_tags().update(selected)
        getattr(self.ai, "bench_group0_tags", set()).difference_update(selected)
        self.units = desired_counts
        self.alive_counts.update({name: self.alive_counts.get(name, 0) for name in desired_counts})
        self.membership_error = None
        self._membership_revision = revision

    def _local_binding_counts(self, desired: Optional[Mapping[str, int]] = None) -> Dict[str, int]:
        """Stock this mission must acquire before pending tag transfers finish.

        The public task already reflects the final split. A newly staged source
        must first bind its outgoing stock as well; pending incoming stock still
        belongs to another mission and must never be taken from group_0.
        """
        desired = self.units if desired is None else desired
        names = set(desired) | set(self._outgoing_pending_counts) | set(self._external_pending_counts)
        counts = {
            name: max(0, int(desired.get(name, 0))
                      + int(self._outgoing_pending_counts.get(name, 0))
                      - int(self._external_pending_counts.get(name, 0)))
            for name in names
        }
        return {name: count for name, count in counts.items() if count > 0}

    def absorb_units(
        self, source: "ActCombatMission", requested: Mapping[str, int], *,
        destination_group: str,
    ) -> bool:
        """Transfer a complete requested subset without passing through group_0."""
        if source is self or source.end_reason:
            return False
        free_units, cargo_tags = source._collect_mission_units()
        source._refresh_alive_counts(free_units, cargo_tags)
        selected: List[int] = []
        for name, need in requested.items():
            candidates = sorted(
                (
                    unit for unit in free_units
                    if self._platform_name(unit.type_id) == str(name)
                    and unit.tag not in selected
                ),
                key=lambda unit: unit.tag,
            )
            if len(candidates) < int(need):
                return False
            selected.extend(unit.tag for unit in candidates[:int(need)])
        if not selected:
            return False
        selected_set = set(selected)
        source._tags = [tag for tag in source._tags if tag not in selected_set]
        source._joining_tags.difference_update(selected_set)
        if self._tags:
            self._joining_tags.update(selected_set)
        self._tags.extend(tag for tag in selected if tag not in self._tags)
        self._reserved_tags().update(selected)
        self._bound = True
        for name, count in requested.items():
            for pending in (self._external_pending_counts, source._outgoing_pending_counts):
                remaining = int(pending.get(name, 0)) - int(count)
                if remaining > 0:
                    pending[name] = remaining
                else:
                    pending.pop(name, None)
        if not source._tags:
            source._bound = False
            source.end_reason = f"transferred_into:{destination_group}"
        return True

    def absorb_group(self, source: "ActCombatMission", *, destination_group: str) -> None:
        """Move source ownership into this mission without releasing through group_0."""
        if source is self or source.end_reason:
            return
        free_units, cargo_tags = source._collect_mission_units()
        source._refresh_alive_counts(free_units, cargo_tags)
        source.merge_transferred_counts = {
            str(name): int(count)
            for name, count in source.alive_counts.items()
            if int(count) > 0
        }
        transferred = [tag for tag in source._tags if tag not in self._tags]
        if self._tags:
            self._joining_tags.update(transferred)
        self._tags.extend(transferred)
        self._reserved_tags().update(transferred)
        for name, count in source.units.items():
            self.units[name] = int(self.units.get(name, 0)) + int(count)
        self.peak_loaded_units = max(self.peak_loaded_units, source.peak_loaded_units)
        self.drop_unloaded = self.drop_unloaded or source.drop_unloaded
        source._tags = []
        source._bound = False
        source.end_reason = f"merged_into:{destination_group}"

    def _bind_units(self) -> bool:
        requested = self._local_binding_counts()
        if self._external_pending_counts and not requested:
            # The ownership transfer at the end of this macro frame will bind
            # the mission. Do not accidentally select equivalent group_0 units.
            return False
        selected, error = self._select_group0_units(requested)
        if error:
            self.failure_reason = error
            return False
        reserved = self._reserved_tags()
        self._tags = selected
        reserved.update(selected)
        getattr(self.ai, "bench_group0_tags", set()).difference_update(selected)
        self._bound = True
        return True

    def _passenger_tags(self, transporters) -> set:
        tags = set()
        for transport in transporters:
            for passenger in getattr(transport, "passengers", []) or []:
                tags.add(int(passenger.tag))
        return tags

    @property
    def retreat_active(self) -> bool:
        # Nexus Recall starts before its remaining walkers enter withdrawal.
        return self.phase == "withdrawing" or self.recall_status == "pending"

    def _mission_control_units(self, units):
        """Keep ownership while emergency defense temporarily controls a member."""
        emergency = getattr(self.ai, "bench_emergency_defense_tags", set())
        return units.filter(lambda unit: unit.tag not in emergency)

    def _collect_mission_units(self):
        """Living free units plus cargo still owned by this mission."""
        from sc2.units import Units

        free = []
        cargo_tags = set()
        missing = []
        for tag in list(self._tags):
            unit = self.ai.units.find_by_tag(tag)
            if unit is not None and unit.is_ready:
                free.append(unit)
                for passenger in getattr(unit, "passengers", []) or []:
                    cargo_tags.add(int(passenger.tag))
                continue
            missing.append(tag)

        # Tags that vanished may be inside a mission carrier.
        still_owned = []
        carrier_types = tuple(_CARRIER_LOAD) + (UnitTypeId.WARPPRISMPHASING,)
        owned_tags = set(self._tags) | {unit.tag for unit in free}
        for tag in missing:
            if tag in cargo_tags:
                still_owned.append(tag)
                continue
            found = False
            for carrier_type in carrier_types:
                for carrier in self.ai.units(carrier_type):
                    if carrier.tag not in owned_tags:
                        continue
                    for passenger in getattr(carrier, "passengers", []) or []:
                        if int(passenger.tag) == int(tag):
                            still_owned.append(tag)
                            cargo_tags.add(int(tag))
                            found = True
                            break
                    if found:
                        break
                if found:
                    break

        # Transitional frames can expose a passenger in both ai.units and
        # carrier.passengers. Cargo stays owned, but has no on-map micro.
        cargo_tags.intersection_update(self._tags)
        free = [unit for unit in free if unit.tag not in cargo_tags]
        living_tags = {unit.tag for unit in free} | set(still_owned) | cargo_tags
        self._reserved_tags().difference_update(set(self._tags) - living_tags)
        self._tags = [unit.tag for unit in free] + sorted(living_tags - {unit.tag for unit in free})
        self.peak_loaded_units = max(self.peak_loaded_units, len(cargo_tags & living_tags))
        return Units(free, self.ai), cargo_tags

    @property
    def regrouping_counts(self) -> Dict[str, int]:
        # A withdrawal (including Recall) can begin after this frame's count.
        return {} if self.phase == "withdrawing" else self._regrouping_counts

    def _refresh_alive_counts(self, free_units, cargo_tags: set) -> None:
        from sc2bench_env.backends.sharpy.combat_observation import update_regrouping

        loans = set(self._tags).intersection(getattr(self.ai, "bench_emergency_defense_tags", ()))
        if self.style == "attack" and self.phase == "fight":
            # A released defender rejoins like a reinforcement. It cannot set
            # the march pace of a column that has continued across the map.
            self._joining_tags.update(self._defense_loans - loans)
        self._defense_loans = loans
        self._regrouping_counts = update_regrouping(
            self._joining_tags, free_units, cargo_tags, self._platform_name,
            defending_tags=loans,
        )
        counts = {name: 0 for name in self.units}
        cloaked_counts: Dict[str, int] = {}
        form_counts: Dict[str, int] = {}
        loaded_counts: Dict[str, int] = {}
        counted = set()
        for unit in free_units:
            name = self._platform_name(unit.type_id)
            if name in counts:
                counts[name] += 1
                counted.add(unit.tag)
                if getattr(unit, "is_cloaked", False):
                    cloaked_counts[name] = cloaked_counts.get(name, 0) + 1
            form_key = _FORM_TYPE_KEYS.get(unit.type_id)
            if form_key is not None:
                form_counts[form_key] = form_counts.get(form_key, 0) + 1
            for passenger in getattr(unit, "passengers", []) or []:
                pname = self._platform_name(passenger.type_id)
                if int(passenger.tag) in cargo_tags and pname in counts and passenger.tag not in counted:
                    counts[pname] += 1
                    counted.add(passenger.tag)
                    loaded_counts[pname] = loaded_counts.get(pname, 0) + 1
        self.alive_counts = counts
        self.cloaked_counts = cloaked_counts
        self.form_counts = form_counts
        self.loaded_counts = loaded_counts
        self._refresh_skill_evidence(free_units)

    def _refresh_skill_evidence(self, free_units) -> None:
        """Accumulate observed casts/forms so E2E can assert real skill use."""
        evidence = dict(self.skill_evidence)
        for unit in free_units:
            for order in getattr(unit, "orders", []) or []:
                text = str(getattr(getattr(order, "ability", None), "id", "") or "")
                upper = text.upper()
                for hint, key in _SKILL_ORDER_HINTS:
                    if hint in upper:
                        evidence[key] = int(evidence.get(key, 0)) + 1
            form_key = _FORM_TYPE_KEYS.get(unit.type_id)
            if form_key is not None:
                evidence[form_key] = max(
                    int(evidence.get(form_key, 0)),
                    int(self.form_counts.get(form_key, 0)),
                )
            if getattr(unit, "is_cloaked", False):
                name = self._platform_name(unit.type_id)
                if name:
                    key = f"{name}_cloaked"
                    evidence[key] = max(int(evidence.get(key, 0)), 1)
        # Own Auto Turrets are Raven skill products, not train targets.
        turrets = getattr(self.ai, "units", None)
        if turrets is not None:
            try:
                count = turrets(UnitTypeId.AUTOTURRET).amount
                structures = getattr(self.ai, "structures", None)
                if structures is not None:
                    count += structures(UnitTypeId.AUTOTURRET).amount
            except Exception:
                count = 0
            if count:
                evidence["raven_turret"] = max(int(evidence.get("raven_turret", 0)), int(count))
        # Enemy Interference Matrix / Anti-Armor buffs prove Raven casts landed.
        try:
            from sc2.ids.buff_id import BuffId
            from sc2bench_env.backends.sharpy.compat import has_antiarmor_debuff
            version = getattr(getattr(getattr(self, "knowledge", None), "version_manager", None),
                              "full_version", "")
            for enemy in list(self.ai.enemy_units) + list(self.ai.enemy_structures):
                if not self._is_visible_enemy(enemy):
                    continue
                if enemy.has_buff(BuffId.LOCKON):
                    evidence["cyclone_lock_hit"] = int(evidence.get("cyclone_lock_hit", 0)) + 1
                if enemy.has_buff(BuffId.EMPDECLOAK):
                    evidence["ghost_emp_hit"] = int(evidence.get("ghost_emp_hit", 0)) + 1
                if enemy.has_buff(BuffId.RAVENSCRAMBLERMISSILE):
                    evidence["raven_matrix_hit"] = int(evidence.get("raven_matrix_hit", 0)) + 1
                if has_antiarmor_debuff(enemy, version):
                    evidence["raven_antiarmor_hit"] = int(evidence.get("raven_antiarmor_hit", 0)) + 1
        except Exception:
            pass
        self.skill_evidence = evidence

    def _release(self, reason: str) -> bool:
        from sharpy.managers.core.roles import UnitTask

        reserved = self._reserved_tags()
        free, _cargo = self._collect_mission_units()
        free = self._mission_control_units(free)
        if free.exists:
            self.roles.set_tasks(UnitTask.Idle, free)
        for tag in list(self._tags):
            reserved.discard(tag)
        if reason in {"withdrawn", "target_cleared"}:
            getattr(self.ai, "bench_group0_tags", set()).update(unit.tag for unit in free)
        self._tags = []
        self.end_reason = reason
        return True

    def _run_load(self, free_units, target: Point2) -> None:
        from sc2bench_env.backends.sharpy.combat_styles import DROP_LOAD_TIMEOUT_SECONDS
        self.transport_activity = "load"

        carriers = self._mission_carriers(free_units)
        passengers = free_units.filter(self._is_passenger)
        if not carriers.exists:
            self.phase = "fight"
            return
        for carrier in carriers:
            if carrier.type_id == UnitTypeId.WARPPRISMPHASING:
                carrier(AbilityId.MORPH_WARPPRISMTRANSPORTMODE)
                return
        now = float(self.ai.time)
        if self._load_started_at is None:
            self._load_started_at = now
        loaded = any(unit.cargo_used > 0 for unit in carriers)
        assignments, complete = self._transport_load_plan(carriers, passengers)
        timed_out = passengers.exists and now - self._load_started_at >= DROP_LOAD_TIMEOUT_SECONDS
        if self._require_full_transport and (
                not complete or not self._all_ground_transportable(free_units) or timed_out):
            # Reinforcements, carrier loss or a stuck passenger can invalidate
            # an accepted plan. Rejoin locally instead of splitting the army.
            self._unload_here = True
            self._unload_started_at = None
            self.phase = "unload" if loaded else "fight"
            if loaded:
                self._run_unload(free_units, target)
            return
        if not passengers.exists:
            self.phase = "transit"
            return
        if not assignments or timed_out:
            self.phase = "transit" if loaded else "fight"
            return
        issued_load = set()
        for unit, nearest in assignments:
            from sc2bench_env.backends.sharpy.gather import MOBILE_FORM_ABILITIES
            if unit.type_id in MOBILE_FORM_ABILITIES:
                self._move_mobile(unit, nearest.position)
                continue
            if unit.distance_to(nearest) > _LOAD_RADIUS:
                self._move_mobile(unit, nearest.position)
            elif nearest.tag not in issued_load:
                nearest(_CARRIER_LOAD[nearest.type_id], unit)
                issued_load.add(nearest.tag)

    def _run_transit(self, free_units, target: Point2) -> None:
        from sc2bench_env.backends.sharpy.combat_styles import transport_drop_point
        self.transport_activity = "transit"

        carriers = self._mission_carriers(free_units).filter(lambda unit: unit.cargo_used > 0)
        if not carriers.exists:
            self.phase = "fight"
            return
        drop_point = target if self.style == "defend" else transport_drop_point(target, self.ai.start_location)
        if all(carrier.distance_to(drop_point) <= _ARRIVAL_RADIUS for carrier in carriers):
            self.phase = "unload"
            return
        for carrier in carriers:
            if carrier.type_id == UnitTypeId.WARPPRISMPHASING:
                carrier(AbilityId.MORPH_WARPPRISMTRANSPORTMODE)
            else:
                carrier.move(drop_point)

    def _issue_unload(self, carrier, point):
        self._last_unload[carrier.tag] = point
        carrier(_CARRIER_UNLOAD[carrier.type_id], point)

    def _rejected_unload_sites(self, carrier):
        """Pathable ground can still be too crowded for a passenger to land."""
        now = float(self.ai.time)
        tag = carrier.tag
        recent = [(p, until) for p, until in self._unload_retries.get(tag, ()) if until > now]
        last = self._last_unload.pop(tag, None)
        if last is not None:
            errors = getattr(getattr(self.ai, "state", None), "action_errors", ())
            if any(e.unit_tag == tag and e.ability_id == _CARRIER_UNLOAD[carrier.type_id].value
                   and e.result == ActionResult.CantUnloadUnitsThere.value for e in errors):
                recent.append((last, now + 12))
        self._unload_retries[tag] = recent
        return [p for p, _ in recent]

    def _unload_point(self, desired: Point2, avoid=()):
        """Nearby ground for passengers, including an interrupted drop over a cliff."""
        pathable = getattr(self.ai, 'in_pathing_grid', None)
        if not callable(pathable) and not avoid:
            return desired
        area = getattr(getattr(self.ai, "game_info", None), "playable_area", None)
        obstacles = [u for u in getattr(self.ai, 'all_units', ())
                     if not getattr(u, 'is_flying', False) and getattr(u, 'is_structure', False)]
        offsets = sorted(((x, y) for x in range(-8, 9) for y in range(-8, 9)
                          if x*x+y*y <= 64), key=lambda p: (p[0]*p[0]+p[1]*p[1], p))
        for offset in offsets:
            point = desired.offset(offset)
            if any(point.distance_to(previous) < 2.5 for previous in avoid):
                continue
            if area is not None and not (area.x + 1 <= point.x < area.x + area.width - 1
                                         and area.y + 1 <= point.y < area.y + area.height - 1):
                continue
            if callable(pathable) and not all(pathable(point.offset(delta))
                       for delta in ((0,0),(.5,0),(-.5,0),(0,.5),(0,-.5))):
                continue
            if any(u.distance_to(point) < float(getattr(u, 'radius', 1)) + .75 for u in obstacles):
                continue
            return point
        return None

    def _run_unload(self, free_units, target: Point2) -> None:
        from sc2bench_env.backends.sharpy.combat_styles import DROP_UNLOAD_TIMEOUT_SECONDS, transport_drop_point
        self.transport_activity = "unload"

        carriers = self._mission_carriers(free_units)
        drop_point = target if self.style == "defend" else transport_drop_point(target, self.ai.start_location)
        remaining = 0
        farthest = 0.0
        transforming = False
        now = float(self.ai.time)
        if self._unload_started_at is None:
            self._unload_started_at = now
            # Finish this drop even if clear search finds a new objective.
            # An explicit order starts a new transport phase.
            self._landing_sites.clear()
            self._drop_origin = drop_point
            self._unload_progress = None
        for carrier in carriers:
            if carrier.type_id == UnitTypeId.WARPPRISMPHASING:
                carrier(AbilityId.MORPH_WARPPRISMTRANSPORTMODE)
                transforming = True
                continue
            if int(getattr(carrier, "cargo_used", 0) or 0) > 0:
                remaining += carrier.cargo_used
                avoid = self._rejected_unload_sites(carrier)
                if self._unload_here:
                    # Contact or an interrupted pickup calls for a local unload.
                    point = self._unload_point(carrier.position, avoid)
                elif carrier.tag in self._landing_sites and self._landing_sites[carrier.tag] not in avoid:
                    point = self._landing_sites[carrier.tag]
                else:
                    # Spread simultaneous landings when there is room.
                    reserved = list(self._landing_sites.values())
                    point = self._unload_point(self._drop_origin, avoid + reserved)
                    if point is None and reserved:
                        point = self._unload_point(self._drop_origin, avoid)
                    if point is not None:
                        self._landing_sites[carrier.tag] = point
                if point is None:
                    continue
                ability = _CARRIER_UNLOAD.get(carrier.type_id)
                distance = carrier.distance_to(point)
                farthest = max(farthest, distance)
                if distance > (1 if avoid else _UNLOAD_RADIUS) or ability is None:
                    carrier.move(point)
                else:
                    self._issue_unload(carrier, point)
        # Time out a stalled drop, not a slow approach. Only a new best
        # distance or less cargo counts, so oscillation cannot reset the clock.
        if (self._unload_progress is None or remaining < self._unload_progress[0]
                or (remaining == self._unload_progress[0] and farthest <= self._unload_progress[1] - 1)):
            self._unload_progress = remaining, farthest
            self._unload_started_at = now
        if not remaining and not transforming:
            self.drop_unloaded = self.peak_loaded_units > 0
            self.phase = "fight"
        elif now - self._unload_started_at >= DROP_UNLOAD_TIMEOUT_SECONDS:
            # Invalid/blocked drop terrain must not leave a permanent unload task.
            self.phase = "withdrawing"

    async def execute(self) -> bool:
        if self.end_reason or self.failure_reason:
            return True

        target = self.ai.start_location if self.style == "clear" else self._resolve_target()
        if target is None:
            self.failure_reason = f"invalid_zone:{self.zone_id}"
            return True

        if not self._bound:
            if not self._bind_units():
                return True

        owned_free, cargo_tags = self._collect_mission_units()
        self._refresh_alive_counts(owned_free, cargo_tags)
        if not owned_free.exists and not cargo_tags:
            if self.recall_status in {"pending", "cast"}:
                self._fail_recall("force_destroyed")
            return self._release("force_destroyed")
        if self._recall_cast_at is not None and self._observe_recall(owned_free):
            if self.end_reason:
                return True
            owned_free, cargo_tags = self._collect_mission_units()
        if self.retreat_active:
            # Reclaim this group's loans before selecting walkers or a Recall area.
            # The normal mission role assignment below also clears Defending.
            borrowed = getattr(self.ai, "bench_emergency_defense_tags", None)
            if borrowed:
                borrowed.difference_update(self._tags)
        free = self._mission_control_units(owned_free)
        if self.recall_status == "pending":
            self._attempt_recall(free)
        if not free.exists:
            self._target_clear_since = None
            return False

        from sharpy.interfaces.combat_manager import MoveType
        from sharpy.managers.core.roles import UnitTask

        if free.exists:
            # Normal task ownership; emergency defense separately borrows members.
            self.roles.set_tasks(UnitTask.Reserved, free)

        hold_creep = self.style == "defend" and self.phase not in {"load", "transit", "unload", "withdrawing"}
        self._sync_overlord_creep(free, target, hold_creep)

        if self.phase == "withdrawing":
            if self.retreat_method == "zone":
                return self._run_withdraw(free, target)
            return self._run_withdraw(free)

        if self.style == "clear":
            from sc2bench_env.backends.sharpy.zone_contents import is_currently_visible_enemy

            registry = getattr(self.ai, "zone_registry", None)
            previous = self.clear_search.current
            contact = any(
                is_currently_visible_enemy(enemy)
                and any(unit.distance_to(enemy) <= max(15, float(getattr(unit, "sight_range", 0)))
                        and (self._can_hit(unit, enemy) or self._can_hit(enemy, unit))
                        for unit in free)
                for enemy in list(self.ai.enemy_units) + list(self.ai.enemy_structures)
            )
            target = await self.clear_search.update(
                self.ai, registry, free, lambda unit, enemy: self._clear_weapon_range(unit, enemy) > 0,
                self._clear_weapon_range,
                in_contact=contact or self.phase in {"load", "transit", "unload"},
                can_transport=bool(self._mission_carriers(free)),
                check_weapons=not cargo_tags,
            )
            if target is None:
                target = next(iter(free)).position if free else self.ai.start_location
            current = self.clear_search.current
            if self.phase == "fight" and current is not None and (
                previous is None or previous.key != current.key
            ):
                self._transport_attempted = False
                self._load_started_at = self._unload_started_at = None
            if (self.phase == "fight" and self.clear_search.phase in {"searching", "waiting"} and not cargo_tags
                    and not any(unit.cargo_used > 0 for unit in self._mission_carriers(free))):
                # Search parties are virtual subsets of this mission. Running
                # micro separately prevents its regroup/march logic from
                # pulling every scout back into the original whole army.
                from sc2.units import Units

                self._configure_micro_boundary(None)
                self.transport_activity = "support"
                for members, objective in self.clear_search.search_parties(free):
                    if objective is None:
                        # No reachable search point for this party. Do not
                        # send it back to the whole group's center.
                        for unit in members:
                            self._move_mobile(unit, unit.position)
                    elif members:
                        # Virtual search parties have separate support scopes.
                        # A ground party must not make a later air scout wait
                        # for ground peers that belong to another party.
                        rules = self._micro_rules if self._micro_started else None
                        previous_expected = getattr(rules, "support_ground_expected", False)
                        if rules is not None:
                            rules.support_ground_expected = any(not unit.is_flying for unit in members)
                        try:
                            await self._drive_combat(Units(members, self.ai), objective, MoveType.Assault)
                        finally:
                            if rules is not None:
                                rules.support_ground_expected = previous_expected
                return False

        _, zone = self._resolve_zone()
        if self.style == "defend" and zone is not None:
            zone_center = zone.center_location
            target = self._defend_target(zone_center, zone)
        self._configure_micro_boundary(zone)

        if self._target_confirmed_clear(free, zone, target):
            self._hold_cleared_objective()
            if zone is not None:
                target = self._defend_target(zone.center_location, zone)
            self._configure_micro_boundary(zone)

        # No style-selected drops. Decide from current owned units and contact.
        # A delayed LOAD result must not leave cargo trapped in heal/escort.
        if self.phase == "fight" and any(unit.cargo_used > 0 for unit in self._mission_carriers(free)):
            self.phase = "unload" if self._unload_here else "transit"
            self._transport_attempted = True
        self._maybe_start_transport(free, target)
        transport_phase = self.phase
        if transport_phase in {"load", "transit"} and self._transport_contact(free):
            self.phase = "unload" if any(unit.cargo_used > 0 for unit in self._mission_carriers(free)) else "fight"
            self._unload_here = True
            self._unload_started_at = None
        transport_phase = self.phase
        if transport_phase == "load":
            self._run_load(free, target)
        elif transport_phase == "transit":
            self._run_transit(free, target)
        elif transport_phase == "unload":
            self._run_unload(free, target)
        if transport_phase in {"load", "transit", "unload"}:
            # Ground leftovers and other unit types continue moving/fighting.
            # Exclude explicit transport commands so combat micro cannot
            # overwrite LOAD/UNLOAD/MOVE in the same frame.
            if transport_phase == "load":
                support = free.filter(lambda unit: unit.type_id not in _CARRIER_LOAD
                                      and unit.type_id != UnitTypeId.WARPPRISMPHASING
                                      and not self._is_passenger(unit))
            else:
                support = free.filter(lambda unit: unit.type_id not in _CARRIER_LOAD
                                      or unit.cargo_used == 0)
            if support.exists:
                await self._drive_combat(support, target, MoveType.Assault)
            return False

        from sc2bench_env.backends.sharpy.combat_styles import style_move_type_name

        move_name = style_move_type_name(self.style)
        move_type = getattr(MoveType, move_name, MoveType.Assault)
        self.transport_activity = "support"
        target = self._local_attack_point(free, zone, target)
        rules = self._micro_rules if self._micro_started else None
        if rules is not None and self.style == "attack" and self.phase == "fight":
            rules.attack_zone = zone
        try:
            await self._drive_combat(free, target, move_type)
        finally:
            if rules is not None:
                rules.attack_zone = None
        return False

    def _army_in_contact(self, units) -> bool:
        """A visible enemy near the army, or already in weapon range, ends the march leash."""
        from sc2bench_env.backends.sharpy.combat_styles import MARCH_CONTACT_RADIUS

        enemies = [
            enemy for enemy in list(self.ai.enemy_units) + list(self.ai.enemy_structures)
            if self._is_visible_enemy(enemy)
        ]
        if not enemies:
            return False
        for unit in units:
            if getattr(unit, "is_structure", False):
                continue
            for enemy in enemies:
                try:
                    distance = float(unit.distance_to(enemy))
                except (AttributeError, TypeError, ValueError):
                    continue
                if distance <= max(MARCH_CONTACT_RADIUS, float(getattr(unit,"sight_range",0))):
                    return True
                # Either side may already be firing. A shorter friendly
                # weapon must not hide the enemy's longer engagement range.
                for attacker, target in ((unit, enemy), (enemy, unit)):
                    if not self._can_hit(attacker, target):
                        continue
                    try:
                        reach = float(self.unit_values.real_range(attacker, target))
                    except (AttributeError, TypeError, ValueError):
                        reach = 0.0
                    if reach > 0 and distance <= reach + 0.5:
                        return True
        return False

    def _units_to_keep_with_army(self, units, target):
        """Fast attackers wait just ahead of the slower body instead of stringing out."""
        from sc2bench_env.backends.sharpy.combat_styles import march_formation, march_pacers

        if self.style not in {"attack", "clear"}:
            return [], None
        # A reinforcement fights its own contacts, but cannot release or
        # slow the main column until it has actually joined that column.
        if self._joining_tags and self.style == "attack" and self.phase == "fight":
            units = [unit for unit in units if unit.tag not in self._joining_tags]
        if self._army_in_contact(units):
            self._march_history.clear()
            return [], None
        pacers = march_pacers(units, target, self.ai.time, self._march_history)
        ahead, hold, _rear = march_formation(pacers, target)
        return ahead, hold

    def _move_mobile(self, unit, point):
        """Leave a fixed form before a direct march or boarding movement."""
        if unit.tag in getattr(self.ai, 'unit_tags_received_action', set()):
            return
        from sc2bench_env.backends.sharpy.micro import _form_change_pending
        if _form_change_pending(unit):
            return
        from sc2bench_env.backends.sharpy.gather import MOBILE_FORM_ABILITIES
        release = MOBILE_FORM_ABILITIES.get(unit.type_id)
        if release is not None:
            if not any(getattr(getattr(o, 'ability', None), 'id', None) == release
                       for o in getattr(unit, 'orders', ())):
                unit(release, None)
        else:
            unit.move(point)

    async def _drive_combat(self, units, target, move_type):
        units = self._mission_control_units(units)
        if not units.exists:
            return
        attacking = self.style == "attack" and self.phase == "fight"
        cover = None
        if attacking and self._micro_started and getattr(move_type, "name", "") == "Assault":
            from sc2bench_env.backends.sharpy.ramp_approach import ramp_cover

            joining = getattr(self, "_joining_tags", ())
            cover = ramp_cover(self, [u for u in units if u.tag not in joining], target)
        ahead, hold = [], None
        if self.style != "clear" and getattr(move_type, "name", "") == "Assault":
            ahead, hold = self._units_to_keep_with_army(units, target)
            if cover:
                ahead = [unit for unit in ahead if unit.tag not in cover.aircraft
                         and unit.tag not in cover.guns and unit.tag not in cover.screen]
        held = {unit.tag for unit in ahead}
        locked = set(getattr(self, "_creep_locked", set()))
        for unit in units:
            if unit.tag in locked or unit.tag in held:
                continue
            self.combat.add_unit(unit)
        rules = self._micro_rules if self._micro_started else None
        if rules is not None and any(not unit.is_flying for unit in units):
            # If this army loses its ground body, surviving healers must not
            # turn the old assault into a solo flight to the enemy base.
            rules.support_ground_expected = True
        if self.style == "clear":
            # Search parties must converge on the contact itself, not on a
            # nearer friendly cluster. Preserve unit micro and pathfinding;
            # only bypass Sharpy's higher-level regroup/centroid detour.
            from copy import copy

            source = rules if rules is not None else getattr(self.combat, "default_rules", None)
            if source is not None:
                rules = copy(source)
                rules.regroup = False
                rules.clearing_objectives = True
        if hasattr(rules, "prepare_combat"):
            await rules.prepare_combat(units, self.ai)
        if any(unit.tag not in held and unit.tag not in locked for unit in units):
            # A fast support aircraft may already be a separate Sharpy group.
            # Keep its escort anchor within this mission, including held ground
            # members, rather than falling back to the distant attack target.
            support_rules = rules if rules is not None else getattr(self.combat, "default_rules", None)
            previous_mission_units = getattr(support_rules, "mission_units", ())
            if support_rules is not None:
                support_rules.mission_units = tuple(unit for unit in units if unit.tag not in locked)
            # The final-command wrappers belong to this mission's original
            # rules even when clear temporarily copies its group settings.
            formation_rules = self._micro_rules if self._micro_started else None
            previous_context = getattr(formation_rules, "formation_context", None)
            # Defend and clear also use Assault, but keep their own deployment timing.
            if formation_rules is not None:
                formation_rules.formation_context = None
                if attacking and not getattr(formation_rules, "escorting_attack", False):
                    from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon

                    formation_rules.escorting_attack = any(has_active_weapon(u) for u in units)
                if attacking and getattr(formation_rules, "terran_formation", "legacy") == "roles":
                    # Rank adjustments belong to local approach/contact, not
                    # a long march. Repeated short destinations brake the rear
                    # column and can make the shared march leash pull it back.
                    # Distant scouting vision must not activate another group.
                    local_tags = {unit.tag for unit in units
                                  if unit.tag not in held and unit.tag not in locked
                                  and self._army_in_contact([unit])}
                    if local_tags:
                        goal = getattr(target, "position", target)
                        formation_rules.formation_context = {
                            "tags": local_tags,
                            "goal": tuple(goal),
                        }
            if (formation_rules is not None and self.style in {"attack", "clear"}
                    and getattr(move_type, "name", "") == "Assault" and self.phase == "fight"):
                from sc2bench_env.backends.sharpy.ranged_spacing import RangedSpacing

                if self._ranged_spacing is None:
                    self._ranged_spacing = RangedSpacing()
                formation_rules.spacing = self._ranged_spacing
            if formation_rules is not None:
                formation_rules.immediate_attack_siege = attacking
                formation_rules.ramp_cover = cover
            try:
                self.combat.execute(target, move_type, rules)
            finally:
                if support_rules is not None:
                    support_rules.mission_units = previous_mission_units
                if formation_rules is not None:
                    formation_rules.formation_context = previous_context
                    formation_rules.spacing = None
                    formation_rules.immediate_attack_siege = False
                    formation_rules.ramp_cover = None
        if hold is not None:
            for unit in ahead:
                if unit.tag not in locked:
                    self._move_mobile(unit, hold)
