"""Defensive building positions. Agent build() stays coordinate-free.

Legal grid points are scored here. When no defensive spot is usable, the
caller falls back to the normal Terran grid so the build does not stall.
"""
from __future__ import annotations


from math import hypot
from typing import Any, Optional, Sequence

from sc2.ids.unit_typeid import UnitTypeId
from sharpy.managers.core.grids import BlockerType, BuildArea
from sharpy.plans.acts import GridBuilding

from sc2bench_env.backends.sharpy.holding import base_ramps, holding_region

TURRET_RANGE = 7.0
TURRET_OVERLAP = 6.0
RAMP_CLEARANCE = 3.5
DEFENSE_SEPARATION = 2.5
SENSOR_MAX_FROM_BASE = 22.0
DEFENSE_KINDS = frozenset({
    "bunker", "missile_turret", "sensor_tower", "photon_cannon", "shield_battery",
    "spine_crawler", "spore_crawler",
})
DEFENSE_TYPES = {
    "bunker": UnitTypeId.BUNKER,
    "missile_turret": UnitTypeId.MISSILETURRET,
    "sensor_tower": UnitTypeId.SENSORTOWER,
    "photon_cannon": UnitTypeId.PHOTONCANNON,
    "shield_battery": UnitTypeId.SHIELDBATTERY,
    "spine_crawler": UnitTypeId.SPINECRAWLER,
    "spore_crawler": UnitTypeId.SPORECRAWLER,
}


def _xy(point) -> tuple[float, float]:
    if isinstance(point, tuple):
        return (float(point[0]), float(point[1]))
    return (float(point.x), float(point.y))


def _dist(left, right) -> float:
    ax, ay = _xy(left)
    bx, by = _xy(right)
    return hypot(ax - bx, ay - by)


def _nearest(point, others: Sequence[Any]) -> float:
    if not others:
        return 1e9
    return min(_dist(point, other) for other in others)


def choose_defense_position(
    kind: str,
    candidates: Sequence[Any],
    *,
    ramp_tops: Sequence[Any] = (),
    threatened_ramps: Sequence[Any] = (),
    ramp_bottoms: Sequence[Any] = (),
    minerals: Sequence[Any] = (),
    production: Sequence[Any] = (),
    existing: Sequence[Any] = (),
    townhalls: Sequence[Any] = (),
    map_center: Any = None,
    natural: Any = None,
) -> Any:
    """Return one candidate, or None when the normal grid should be used."""
    usable = [
        point for point in candidates
        if _nearest(point, existing) >= DEFENSE_SEPARATION
        and (kind != "bunker" or _nearest(point, ramp_bottoms) >= RAMP_CLEARANCE)
    ]
    if not usable:
        return None
    scored = {
        "photon_cannon": "missile_turret", "shield_battery": "missile_turret",
        "spine_crawler": "missile_turret", "spore_crawler": "missile_turret",
    }.get(kind, kind)
    if scored == "bunker":
        return _choose_bunker(usable, ramp_tops, threatened_ramps, production)
    if scored == "missile_turret":
        return _choose_turret(usable, minerals, production, existing, townhalls, natural)
    if kind == "sensor_tower":
        return _choose_sensor(usable, townhalls, map_center)
    return None


def _choose_bunker(candidates, ramp_tops, threatened_ramps, production):
    if threatened_ramps:
        point = min(candidates, key=lambda item: _nearest(item, threatened_ramps))
        if _nearest(point, threatened_ramps) <= 10:
            return point
    behind = [
        point for point in candidates
        if 2 <= _nearest(point, ramp_tops) <= 8
    ]
    if behind:
        return min(behind, key=lambda item: _nearest(item, ramp_tops))
    near_production = [
        point for point in candidates
        if 3 <= _nearest(point, production) <= 8
    ]
    if near_production:
        return min(near_production, key=lambda item: _nearest(item, production))
    return None


def _natural_bunker(ai, zone, candidates, grid=None, reserved=()):
    """Prefer the side of the natural's downhill entrance, even before expansion."""
    center = getattr(zone, "center_location", None)
    ramps = getattr(getattr(ai, "game_info", None), "map_ramps", ())
    if center is None or getattr(zone, "is_enemys", False) or not ramps:
        return None
    # Sharpy's zone.ramp can be empty when the exit is far from the minerals.
    # Match our local terrain edges to full ramps to distinguish the route
    # down to the map from the route up to the main.
    exits = base_ramps(ai, zone, center)
    ramps = [
        ramp for ramp in ramps
        if any(ramp.top_center.distance_to(edge.top_center) <= 4 for edge in exits)
        and ai.get_terrain_height(ramp.bottom_center) < ai.get_terrain_height(center)
    ]
    if not ramps:
        return None
    plateau = holding_region(ai, zone, center)
    slots = set(candidates)
    for ramp in sorted(ramps, key=lambda r: r.top_center.distance_to(center)):
        top, bottom = ramp.top_center, ramp.bottom_center
        length = top.distance_to(bottom)
        if length < .1:
            continue
        dx, dy = (top.x - bottom.x) / length, (top.y - bottom.y) / length
        spots = []
        for point in plateau:
            if point.distance_to(top) > 9:
                continue
            x, y = point.x - top.x, point.y - top.y
            # Stay behind the lip and leave the center of the lane clear.
            if x * dx + y * dy < 1 or abs(x * dy - y * dx) < 3:
                continue
            if point.distance_to(bottom) < RAMP_CLEARANCE:
                continue
            if point not in slots:
                # Production blocks often end several tiles short of the ramp.
                # Only use spare ground if the entire footprint is unreserved.
                if grid is None or not grid.query_area(
                    point, BlockerType.Building3x3, lambda cell: cell.Area == BuildArea.Empty
                ):
                    continue
                if any(abs(point.x - p.x) < 3 and abs(point.y - p.y) < 3 for p in reserved):
                    continue
            if any(abs(point.x - s.position.x) < 1.5 + s.radius
                   and abs(point.y - s.position.y) < 1.5 + s.radius
                   for s in ai.structures if not s.is_flying):
                continue
            spots.append(point)
        if spots:
            return min(spots, key=lambda p: p.distance_to(top))
    return None


def _covers(point, targets, existing) -> int:
    covered = 0
    for target in targets:
        if _dist(point, target) > TURRET_RANGE:
            continue
        if any(_dist(target, tower) <= TURRET_RANGE for tower in existing):
            continue
        covered += 1
    return covered


def _choose_turret(candidates, minerals, production, existing, townhalls, natural):
    targets = list(minerals) + list(production)
    air = None
    if natural is not None and townhalls:
        home = _xy(townhalls[0])
        other = _xy(natural)
        air = ((home[0] + other[0]) / 2, (home[1] + other[1]) / 2)
    best = None
    best_key = None
    for point in candidates:
        if any(_dist(point, tower) < TURRET_OVERLAP for tower in existing):
            continue
        cover = _covers(point, targets, existing)
        air_hit = 1 if air is not None and _dist(point, air) <= 8 else 0
        if cover <= 0 and not air_hit:
            continue
        key = (cover, air_hit, -_nearest(point, minerals or production or townhalls))
        if best_key is None or key > best_key:
            best, best_key = point, key
    if best is not None:
        return best
    if minerals:
        point = min(candidates, key=lambda item: _nearest(item, minerals))
        if _nearest(point, minerals) <= 12:
            return point
    return None


def _choose_sensor(candidates, townhalls, map_center):
    if not townhalls or map_center is None:
        return None
    center = _xy(map_center)
    best = None
    best_distance = -1.0
    for point in candidates:
        home = min(townhalls, key=lambda hall: _dist(point, hall))
        distance = _dist(point, home)
        if distance > SENSOR_MAX_FROM_BASE:
            continue
        origin = _xy(home)
        outward = (center[0] - origin[0], center[1] - origin[1])
        delta = (_xy(point)[0] - origin[0], _xy(point)[1] - origin[1])
        if outward[0] * delta[0] + outward[1] * delta[1] <= 0:
            continue
        if distance > best_distance:
            best, best_distance = point, distance
    return best


class DefensiveGridBuilding(GridBuilding):
    """Grid build that prefers a defensive spot, then the normal Terran grid."""

    def __init__(self, unit_type: UnitTypeId, to_count: int, kind: str):
        super().__init__(unit_type, to_count, allow_wall=False)
        self.kind = kind

    async def start(self, knowledge):
        await super().start(knowledge)
        # Supply infrastructure is an explicit Agent decision for every race.
        self.make_pylon = None

    def position_terran(self, count) -> Optional[Any]:
        chosen = self._defensive_position()
        if chosen is not None:
            return chosen
        return super().position_terran(count)

    def position_protoss(self, count) -> Optional[Any]:
        from sc2bench_env.backends.sharpy.races.protoss import ProtossGridBuilding

        return ProtossGridBuilding.position_protoss(self, count)

    def _defensive_position(self, predicate=None):
        solver = self.building_solver
        if solver is None:
            return None
        buildings = self.ai.structures
        reserved = set(getattr(solver, "structure_target_move_location", {}).values())
        addon_spots = set(getattr(solver, "free_addon_locations", ()) or ())
        wall = set(getattr(solver, "wall3x3", ()) or ())
        candidates = []
        for point in getattr(solver, "buildings3x3", ()) or ():
            if point in wall or point in reserved or point in addon_spots:
                continue
            if buildings.closer_than(1, point):
                continue
            if predicate is not None and not predicate(point):
                continue
            candidates.append(point)
        if self.kind == "bunker":
            natural = getattr(self.zone_manager, "own_natural", None)
            point = _natural_bunker(
                self.ai, natural, candidates, getattr(solver, "grid", None), reserved | addon_spots | wall,
            )
            if point is not None:
                main = self.zone_manager.own_main_zone
                if (natural.our_townhall is not None or main is None or main.our_townhall is None
                        or not self._recently_rejected(point)):
                    return point
                # With no base across the ramp, nearby alternatives can all require
                # the same blocked crossing. Use the occupied side during the retry.
                home = main.center_location
                candidates = [p for p in candidates if _dist(p, home) < _dist(p, natural.center_location)]
        if not candidates:
            return None
        ramp_tops = []
        ramp_bottoms = []
        threatened = []
        minerals = []
        townhalls = []
        main = getattr(self.zone_manager, "own_main_zone", None)
        for zone in list(getattr(self.zone_manager, "expansion_zones", []) or []):
            if not getattr(zone, "is_ours", False):
                continue
            center = getattr(zone, "center_location", None)
            if center is not None:
                townhalls.append(center)
            for mineral in getattr(zone, "mineral_fields", []) or []:
                position = getattr(mineral, "position", None)
                if position is not None:
                    minerals.append(position)
            ramp = getattr(zone, "ramp", None)
            top = getattr(ramp, "top_center", None)
            bottom = getattr(ramp, "bottom_center", None)
            if top is not None:
                ramp_tops.append(top)
                if getattr(zone, "is_under_attack", False):
                    threatened.append(top)
            if bottom is not None:
                ramp_bottoms.append(bottom)
        production = [
            structure.position
            for structure in self.ai.structures
            if structure.type_id in {
                UnitTypeId.BARRACKS, UnitTypeId.FACTORY, UnitTypeId.STARPORT,
                UnitTypeId.GATEWAY, UnitTypeId.ROBOTICSFACILITY, UnitTypeId.STARGATE,
            }
        ]
        existing = [
            structure.position
            for structure in self.ai.structures
            if structure.type_id in set(DEFENSE_TYPES.values())
        ]
        natural = None
        if main is not None and getattr(main, "center_location", None) is not None:
            others = [
                hall for hall in townhalls
                if _dist(hall, main.center_location) > 5
            ]
            if others:
                natural = min(others, key=lambda hall: _dist(hall, main.center_location))
        map_center = getattr(getattr(self.ai, "game_info", None), "map_center", None)
        return choose_defense_position(
            self.kind,
            candidates,
            ramp_tops=ramp_tops,
            threatened_ramps=threatened,
            ramp_bottoms=ramp_bottoms,
            minerals=minerals,
            production=production,
            existing=existing,
            townhalls=townhalls,
            map_center=map_center,
            natural=natural,
        )


class ZergDefensiveGridBuilding(DefensiveGridBuilding):
    """Prefer defensive positions that are legal on creep.

    Sharpy's generic ``GridBuilding`` creates a Pylon helper whenever a build
    position is unavailable. The platform disables that fallback for all races.
    """

    def __init__(self, unit_type: UnitTypeId, to_count: int, kind: str):
        super().__init__(unit_type, to_count, kind)
        self.waiting_reason = None

    async def start(self, knowledge):
        await super().start(knowledge)
        self.make_pylon = None

    def position_zerg(self, count) -> Optional[Any]:
        creep = self.ai.state.creep
        chosen = self._defensive_position(
            predicate=lambda point: self.is_on_creep(creep, point),
        )
        if chosen is not None:
            return chosen
        return GridBuilding.position_zerg(self, count)

    async def execute(self) -> bool:
        self.waiting_reason = None
        done = await super().execute()
        if done:
            return True
        count = self.get_count(self.unit_type, include_pending=False, include_not_ready=True)
        if count < self.to_count and self.position_zerg(count) is None:
            self.waiting_reason = "no_creep"
        return False
