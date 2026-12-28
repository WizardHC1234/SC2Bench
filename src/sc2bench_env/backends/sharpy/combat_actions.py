"""Explicit combat actions that need platform-level handling."""
from sc2.position import Point2
from sharpy.combat.action import Action, NoAction
from sharpy.combat.move_type import MoveType

from .weapon_facts import has_active_weapon


def escort_route(micro, unit):
    """Return the escort point and whether the attack lost its armed screen."""
    rules = getattr(micro, "rules", None)
    if (micro.move_type != MoveType.Assault or getattr(rules, "hold_position", False)
            or getattr(unit, "cargo_used", 0)):
        return None, False
    peers = [p for p in getattr(rules, "mission_units", ())
             if p.tag != unit.tag and not p.is_structure and has_active_weapon(p)]
    if not peers and not getattr(rules, "escorting_attack", False):
        return None, False  # A separate scout or transport has its own destination.
    threats = [e for e in micro.enemies_near_by if getattr(e, "can_attack_air", False)
               and has_active_weapon(e)]
    if not peers:
        # The old attack is not an order to scout alone. Break the previous
        # move, but allow local evasion, a replacement screen or a new order.
        rules.waiting_escorts.add(unit.tag)
        if threats:
            return micro.pather.find_weak_influence_air(unit.position, unit.sight_range), True
        return unit.position, True
    nearest = min(peers, key=unit.distance_to)
    radius = getattr(rules, "own_group_distance", 7)
    group = [p.position for p in peers if nearest.distance_to(p) <= radius]
    center = Point2.center(group)
    # Fly over cover, on the far side of the formation from enemy anti-air.
    if threats:
        threat = min(threats, key=center.distance_to)
        return max(group, key=threat.distance_to), False
    return center, False


def detector_approach(micro, unit):
    """Reach the sight line before switching into stationary detection."""
    ramp = getattr(getattr(micro, "rules", None), "ramp_cover", None)
    if ramp and unit.tag in ramp.aircraft and micro.move_type == MoveType.Assault:
        point = ramp.aircraft[unit.tag]
        if unit.distance_to(point) > unit.radius and not any(
                enemy.is_cloaked or enemy.is_burrowed for enemy in micro.enemies_near_by):
            return Action(point, False)
    return None


class SafetyRetreatAction(Action):
    """A specialized micro's safe withdrawal or shelter, before station rules."""

    def __init__(self, destination: Point2):
        super().__init__(destination, False)
        self.is_final = True


class NativeChannelNoAction(NoAction):
    """Preserve a native channel or acquisition order observed by micro."""
