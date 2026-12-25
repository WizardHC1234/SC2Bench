"""Local firing positions for ranged units blocked by their own front line."""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, sin

from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId as U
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
    front: Point2
    start: float
    last: float
    gap: float
    origin: Point2
    point: Point2 | None = None
    radius: float = 0
    blocked_by: tuple[int, ...] = ()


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
                or unit.ground_range <= 1 or unit.movement_speed <= 0
                or not rules._formation_movement_orders_only(unit)):
            self.tracked.pop(unit.tag, None)
            return action

        now = micro.ai.time
        if self._time != now:
            self._time = now
            self.tracked = {tag: s for tag, s in self.tracked.items() if 0 <= now - s.last < 1}
            self._visible = [e for e in micro.ai.all_enemy_units if is_currently_visible_enemy(e)]
            self._enemies = [e for e in self._visible if e.can_be_attacked]
            self._hazards = [(p, e.radius) for e in micro.ai.state.effects
                             if e.id in _HAZARDS for p in e.positions]

        if unit.weapon_cooldown != 0:
            self.tracked.pop(unit.tag, None)
            return self._open_lane(rules, micro, unit, action)

        contact = self._contact(micro, unit, action)
        if contact is None:
            self.tracked.pop(unit.tag, None)
            return action
        enemy, reach, distance = contact
        state = self.tracked.get(unit.tag)
        gap = distance - reach
        # The front line can kill several targets while the same rear unit
        # stays blocked. Measure progress into range, not changes of target tag.
        if state is None or enemy.distance_to(state.front) > reach / 2:
            self.tracked[unit.tag] = _Progress(enemy.position, now, now, gap, unit.position)
            return action
        state.last = now
        state.blocked_by = ()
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
        # Only progress into range gives the unit a fresh chance to close
        # normally. Lateral motion and switching targets on the same front
        # should not by themselves reset the timer.
        if gap < state.gap - .7:
            state.gap, state.start = gap, now
        striding = unit.distance_to(state.origin) > 1.5
        state.origin, state.front = unit.position, enemy.position
        if striding or now - state.start < 2:
            return action

        allies = [a for a in micro.group.units if a.tag != unit.tag and not a.is_flying
                  and not a.is_burrowed and unit.distance_to(a) <= 10]
        forward = [a for a in allies if unit.distance_to(a) < 4 and a.distance_to(enemy) < distance]
        if len(forward) < 2 or not any(a.weapon_cooldown > 0 for a in forward):
            return action
        state.point = self._position(rules, micro, unit, enemy, reach, allies)
        if state.point is None:
            if enemy.is_structure:
                state.blocked_by = tuple(a.tag for a in forward)
            return action
        state.start = now
        state.radius = unit.radius
        return Action(state.point, False)

    def _open_lane(self, rules, micro, unit, action):
        """Step off the firing line during reload only at an undefended structure."""
        # Only an attack-move may yield. Keep directed shots, and leave a
        # full controller step before the weapon can fire again.
        if (not self.tracked or not isinstance(action.target, Point2)
                or not isinstance(unit.order_target, int) or unit.weapon_cooldown < micro.client.game_step):
            return action
        target = next((e for e in self._enemies if e.tag == unit.order_target), None)
        if (target is None or not target.is_structure or target.is_flying
                or target.distance_to(action.position) >= unit.distance_to(action.position)
                or not any(unit.tag in s.blocked_by and s.front == target.position
                           for s in self.tracked.values())):
            return action
        if any((not e.is_structure or e.can_attack or e.type_id == U.BUNKER)
               and min(unit.distance_to(e), target.distance_to(e)) <= 15 for e in self._visible):
            return action
        step = 2 * unit.radius
        if unit.distance_to(target) <= unit.radius + target.radius + step:
            return action
        point = unit.position.towards(target.position, step)
        return Action(point, False) if self._safe(rules, micro, unit, point) else action

    def _contact(self, micro, unit, action):
        """Keep any current shot, even if the original order targets something else."""
        focus = getattr(action.target, "tag", None)
        best = None
        for enemy in self._enemies:
            distance = unit.distance_to(enemy)
            if distance > 15:
                continue
            reach = micro.unit_values.real_range(unit, enemy)
            if reach <= 0:
                continue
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

        # A ready front-line weapon still occupies its footprint. Other
        # stalled units can fan out together to distinct firing positions.
        distance = unit.distance_to(enemy)
        blockers = [a for a in allies if a.weapon_cooldown > 0 or a.distance_to(enemy) < distance]

        def clear_lane(point):
            dx, dy = point.x - unit.position.x, point.y - unit.position.y
            length_sq = dx * dx + dy * dy
            for ally in blockers:
                ax, ay = ally.position.x - unit.position.x, ally.position.y - unit.position.y
                t = (ax * dx + ay * dy) / length_sq
                if 0 < t < 1 and (ax - t * dx) ** 2 + (ay - t * dy) ** 2 < (ally.radius + unit.radius) ** 2:
                    return False
            return all(micro.ai.in_pathing_grid(unit.position.towards(point, d))
                       for d in range(1, int(unit.distance_to(point)) + 1))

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
