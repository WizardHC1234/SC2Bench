"""Local firing positions for ranged units blocked by their own front line."""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, sin

from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sharpy.combat import Action, MoveType

from .formation import ARMY_FORMS
from .zone_contents import is_currently_visible_enemy


_HAZARDS = {EffectId.BLINDINGCLOUDCP, EffectId.PSISTORMPERSISTENT,
            EffectId.RAVAGERCORROSIVEBILECP, EffectId.NUKEPERSISTENT,
            EffectId.LIBERATORTARGETMORPHPERSISTENT, EffectId.LURKERMP}
_FIGHTERS = {name for name, (_, role, _, domain, mobile) in ARMY_FORMS.items()
             if mobile and domain == "ground" and role in {"main", "screen", "fire_support"}
             and name not in {"SIEGETANK", "COLOSSUS", "HELLIONTANK"}}


@dataclass
class _Progress:
    enemy: int
    start: float
    last: float
    distance: float
    origin: Point2
    point: Point2 | None = None
    radius: float = 0


class RangedSpacing:
    """One mission's short-lived stall history and reserved firing positions."""

    def __init__(self):
        self.tracked: dict[int, _Progress] = {}
        self._time = None

    def adjust(self, rules, micro, unit, action):
        if (micro.move_type != MoveType.Assault or rules.hold_position
                or not action.is_attack or action.ability is not None or action.is_final
                or action.position is None or unit.type_id.name not in _FIGHTERS
                or unit.is_flying or unit.is_burrowed
                or unit.ground_range <= 1 or unit.movement_speed <= 0 or unit.weapon_cooldown != 0
                or not rules._formation_movement_orders_only(unit)):
            self.tracked.pop(unit.tag, None)
            return action

        now = micro.ai.time
        if self._time != now:
            self._time = now
            self.tracked = {tag: s for tag, s in self.tracked.items() if 0 <= now - s.last < 1}
            self._enemies = [e for e in micro.ai.all_enemy_units if is_currently_visible_enemy(e)
                             and e.can_be_attacked]
            self._hazards = [(p, e.radius) for e in micro.ai.state.effects
                             if e.id in _HAZARDS for p in e.positions]

        contact = self._contact(micro, unit, action)
        if contact is None:
            self.tracked.pop(unit.tag, None)
            return action
        enemy, reach, distance = contact
        state = self.tracked.get(unit.tag)
        if state is None or state.enemy != enemy.tag:
            self.tracked[unit.tag] = _Progress(enemy.tag, now, now, distance, unit.position)
            return action
        state.last = now
        if state.point is not None:
            # A short commitment avoids switching sides every controller tick.
            if (now - state.start < 3 and .4 < unit.distance_to(state.point) <= 7
                    and enemy.distance_to(state.point) <= reach
                    and not any(a.tag != unit.tag and not a.is_flying and not a.is_burrowed
                                and a.distance_to(state.point) < a.radius + unit.radius
                                for a in micro.group.units)
                    and self._safe(rules, micro, unit, state.point)):
                return Action(state.point, False)
            self.tracked.pop(unit.tag)
            return action
        if abs(distance - state.distance) > .7 or unit.distance_to(state.origin) > 1.5:
            state.start, state.distance, state.origin = now, distance, unit.position
            return action
        if now - state.start < 2:
            return action

        state.start = now
        allies = [a for a in micro.group.units if a.tag != unit.tag and not a.is_flying
                  and not a.is_burrowed and unit.distance_to(a) <= 10]
        forward = [a for a in allies if unit.distance_to(a) < 4 and a.distance_to(enemy) < distance]
        if len(forward) < 2 or not any(a.weapon_cooldown > 0 for a in forward):
            return action
        state.point = self._position(rules, micro, unit, enemy, reach, allies)
        if state.point is None:
            return action
        state.radius = unit.radius
        return Action(state.point, False)

    def _contact(self, micro, unit, action):
        """Keep any current shot, even if the original order targets something else."""
        focus = getattr(action.target, "tag", None)
        upgrade = (unit.type_id == U.HYDRALISK
                   and UpgradeId.EVOLVEGROOVEDSPINES in micro.ai.state.upgrades)
        best = None
        for enemy in self._enemies:
            distance = unit.distance_to(enemy)
            if distance > 15:
                continue
            reach = micro.unit_values.real_range(unit, enemy)
            if reach <= 0:
                continue
            reach += int(upgrade)
            if distance <= reach + .15:
                return None
            if distance > reach + 5 or (focus is not None and focus != enemy.tag):
                continue
            if enemy.distance_to(action.position) >= unit.distance_to(action.position):
                continue
            if best is None or distance - reach < best[2] - best[1]:
                best = enemy, reach, distance
        return best

    def _safe(self, rules, micro, unit, point):
        if rules.boundary is not None and not rules.boundary(point):
            return False
        for center, radius in self._hazards:
            if unit.distance_to(center) <= radius + unit.radius + unit.distance_to(point):
                return False
        return rules._formation_point_is_reachable(micro, unit, point)

    def _position(self, rules, micro, unit, enemy, reach, allies):
        angle = atan2(unit.position.y - enemy.position.y, unit.position.x - enemy.position.x)
        radius = reach - .45
        occupied = [(a.position, a.radius) for a in allies]
        occupied.extend((s.point, s.radius) for s in self.tracked.values() if s.point is not None)
        firing = [a for a in allies if a.weapon_cooldown > 0]

        def clear_lane(point):
            steps = (unit.position.towards(point, d) for d in range(1, int(unit.distance_to(point)) + 1))
            return all(micro.ai.in_pathing_grid(p) and
                       all(a.distance_to(p) >= a.radius + unit.radius for a in firing) for p in steps)

        for offset in (.24, .42, .60, .78, .96, 1.14, 1.32):
            for sign in (-1, 1):
                theta = angle + sign * offset
                point = enemy.position.offset((radius * cos(theta), radius * sin(theta)))
                if unit.distance_to(point) > 7:
                    continue
                if any(point.distance_to(p) < r + unit.radius + .15 for p, r in occupied):
                    continue
                if clear_lane(point) and self._safe(rules, micro, unit, point):
                    return point
        return None
