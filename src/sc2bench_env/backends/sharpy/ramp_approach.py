"""Keep sight over an uphill approach without sending the wing past its screen."""
from dataclasses import dataclass, field

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.managers.core.unit_value import UnitValue

from .combat_styles import MARCH_MAX_AHEAD
from .weapon_facts import has_active_weapon

_SPOTTERS = {U.OBSERVER: 0, U.OVERSEER: 0, U.VIKINGFIGHTER: 0, U.RAVEN: 1, U.MEDIVAC: 2}
_STATIONARY = {U.OBSERVER: U.OBSERVERSIEGEMODE, U.OVERSEER: U.OVERSEERSIEGEMODE}
_TANKS = {U.SIEGETANK, U.SIEGETANKSIEGED}
_BIO = {U.MARINE, U.MARAUDER}


@dataclass
class RampCover:
    aircraft: dict[int, Point2] = field(default_factory=dict)
    guns: set[int] = field(default_factory=set)
    screen: set[int] = field(default_factory=set)


def _uphill_ramp(mission, lead, goal, sight):
    ai = mission.ai
    ramps = [r for r in ai.game_info.map_ramps
             if lead.distance_to(r.bottom_center) <= sight + MARCH_MAX_AHEAD
             and r.top_center.distance_to(goal) < r.bottom_center.distance_to(goal)]
    if not ramps:
        return None
    # The nearest ramp can be on the wrong side of a cliff.
    path, _ = mission.combat.pather.path_finder_terrain.find_path(lead.position, goal)
    route = {Point2(p): i for i, p in enumerate(path[:24])}
    crossings = [(route[p], r) for r in ramps for p in r.points if p in route
                 and ai.get_terrain_height(lead.position) < ai.get_terrain_height(r.top_center)]
    return min(crossings, key=lambda row: row[0])[1] if crossings else None


def _safe_flight(start, end, threats):
    """Check the whole flight, including a turret beside the route."""
    dx, dy = end.x - start.x, end.y - start.y
    length2 = dx * dx + dy * dy
    for enemy, reach in threats:
        offset = enemy.position - start
        along = (offset.x * dx + offset.y * dy) / length2 if length2 else 0
        if along <= 0 and enemy.distance_to(end) > enemy.distance_to(start):
            continue  # Already under fire and moving directly out of range.
        along = min(1, max(0, along))
        nearest = start.offset((dx * along, dy * along))
        if enemy.distance_to(nearest) <= reach:
            return False
    return True


def _air_cover(mission, units, lead, crest, enemies):
    # Prefer a fighter. A support aircraft only changes its idle follow point.
    wing = [v for v in units if v.type_id in _SPOTTERS and not v.cargo_used
            and v.distance_to(lead) <= v.sight_range + MARCH_MAX_AHEAD]
    if not wing:
        return {}
    watch = min(wing, key=lambda v: (_SPOTTERS[v.type_id], v.distance_to(crest), v.tag))
    threats = [(enemy, mission.unit_values.real_range(enemy, watch) + 1)
               for enemy in enemies if mission._can_hit(enemy, watch)]
    if watch.type_id in _STATIONARY:
        # An observer or overseer can often see farther by deploying in place.
        sight = mission.ai.game_data.units[_STATIONARY[watch.type_id].value]._proto.sight_range
        if mission.ai.is_visible(crest) or watch.distance_to(crest) <= sight:
            return {}
        # Catch up only far enough to cover the high ground from behind the line.
        point = crest.towards(lead.position, max(sight - 2, lead.distance_to(crest) - MARCH_MAX_AHEAD))
        return {watch.tag: point} if _safe_flight(watch.position, point, threats) else {}
    cover = {v.tag: lead.position for v in wing if v.type_id == U.VIKINGFIGHTER
             and _safe_flight(v.position, lead.position, threats)}
    # Stop short of the crest. Back the sight line off as anti-air comes into view.
    distance = max(watch.sight_range - 2, lead.distance_to(crest) - MARCH_MAX_AHEAD)
    point = crest.towards(lead.position, distance, limit=True)
    while point.distance_to(lead) > 1:
        if _safe_flight(watch.position, point, threats):
            cover[watch.tag] = point
            break
        point = point.towards(lead, 1)
    return cover


def ramp_cover(mission, units, target):
    if not getattr(getattr(mission.ai, "game_info", None), "map_ramps", None):
        return None
    tanks = [u for u in units if u.type_id in _TANKS]
    if not tanks and not any(u.type_id in _SPOTTERS for u in units):
        return None
    # Check the route from the infantry vanguard while tanks are packing up.
    # Keep the tanks as the formation reference, not the fastest soldier.
    def toward_goal(unit):
        return unit.distance_to(target)

    if tanks:
        anchor = min(tanks, key=toward_goal)
        infantry = [u for u in units if u.type_id in _BIO
                    and u.distance_to(anchor) <= anchor.sight_range + MARCH_MAX_AHEAD]
        lead = min([anchor, *infantry], key=toward_goal)
    else:
        lead = min((u for u in units if not u.is_flying and has_active_weapon(u)),
                   key=toward_goal, default=None)
        if lead is None:
            return None
        anchor = lead
    ramp = _uphill_ramp(mission, lead, target, anchor.sight_range)
    if ramp is None:
        return None
    ai = mission.ai
    crest = ramp.top_center
    height = ai.get_terrain_height(crest)
    if any(not u.is_flying and u.distance_to(crest) <= u.sight_range
           and ai.get_terrain_height(u.position) >= height for u in units):
        return None
    enemies = [e for e in ai.all_enemy_units if mission._is_visible_enemy(e)]
    cover = RampCover(_air_cover(mission, units, lead, crest, enemies))
    if not tanks:
        return cover
    # Keep guns that already cover the ramp ready during first contact.
    # The rest of the column is free to advance, even without air support.
    key = (mission._command_revision, crest)
    first_contact = mission._ramp_key != key
    if first_contact:
        mission._ramp_key = key
        # Allow one unsiege cycle for an escort already moving to give sight.
        # Never renew the wait if the aircraft is diverted or the route is unsafe.
        packing = anchor.is_using_ability(AbilityId.UNSIEGE_UNSIEGE)
        mission._ramp_deadline = ai.time + (5.0 if cover.aircraft and packing else 2.5)
    guns = [u for u in tanks if u.type_id == U.SIEGETANKSIEGED
            and not u.is_using_ability(AbilityId.UNSIEGE_UNSIEGE)]
    approaching = ai.time < mission._ramp_deadline and not ai.is_visible(crest)
    # Without a spotter, give the forward guns one update to acquire targets.
    # Only guns that actually fire can continue covering through their reload.
    if approaching and (cover.aircraft or first_contact):
        front = sorted(guns, key=lambda t: t.distance_to(crest))[:len(tanks) // 2]
        cover.guns = {t.tag for t in front
                      if any(t.distance_to(p) <= t.ground_range + t.radius for p in ramp.lower)}
    defenders = [e for e in enemies if e.type_id == U.SIEGETANKSIEGED]
    # Packing up leaves the column exposed just like moving does.
    rolling = not guns
    trading = cover.aircraft and any(
        t.weapon_cooldown > 0 and t.target_in_range(e) for e in defenders for t in guns
    )
    if (approaching and (rolling or cover.guns)) or trading:
        if not defenders and not cover.aircraft:
            # Without a safe flight ahead, keep a small ground screen moving.
            infantry = sorted(infantry, key=lambda u: u.distance_to(crest))[2:]
        for soldier in infantry:
            if soldier.weapon_cooldown:
                continue
            if not guns and soldier.distance_to(crest) >= anchor.distance_to(crest):
                continue
            if any(soldier.target_in_range(e, 0 if e.type_id in UnitValue.worker_types else 1)
                   or e.target_in_range(soldier) for e in enemies):
                continue
            cover.screen.add(soldier.tag)
    return cover
