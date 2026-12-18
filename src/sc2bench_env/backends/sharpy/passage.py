"""Let a stalled ground march pass a friendly station using native collision avoidance."""
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sharpy.combat import Action, NoAction

from .combat_styles import visible_combat_enemies


_HOLD = {AbilityId.HOLDPOSITION, AbilityId.HOLDPOSITION_HOLD}
_ATTACK = {AbilityId.ATTACK, AbilityId.ATTACK_ATTACK}
_DEPLOYED = {UnitTypeId.SIEGETANKSIEGED, UnitTypeId.LURKERMPBURROWED, UnitTypeId.WIDOWMINEBURROWED}
_STALL_SECONDS = 2.5
_YIELD_SECONDS = 3.0


def _mobile(unit):
    return (unit.type_id not in _DEPLOYED and not unit.is_flying and not unit.is_burrowed and not unit.is_structure
            and unit.movement_speed > 0 and unit.weapon_cooldown <= 0)


def _blockers(mover, goal, guards):
    """Only release the rows across the next few steps, not the whole station."""
    dx, dy = goal.x - mover.position.x, goal.y - mover.position.y
    length = (dx * dx + dy * dy) ** .5
    dx, dy = dx / length, dy / length
    for guard in guards:
        x, y = guard.position.x - mover.position.x, guard.position.y - mover.position.y
        width = mover.radius + guard.radius + 1
        if -guard.radius <= x * dx + y * dy <= min(length, 6) and abs(x * dy - y * dx) <= width:
            yield guard.tag


class ArmyPassage:
    def __init__(self):
        self._progress = {}
        self._active = {}
        self.yielding = set()
        self.released = set()

    def yield_station(self, ai, unit):
        """Release hold once. Idle defenders can be nudged aside by the game."""
        if (not _mobile(unit) or unit.tag in getattr(ai, "bench_emergency_defense_tags", ())
                or unit.tag in getattr(ai, "unit_tags_received_action", ())):
            return None
        if not unit.orders and unit.tag in self.released:
            return NoAction()
        if len(unit.orders) == 1 and unit.orders[0].ability.id in _HOLD:
            self.released.add(unit.tag)
            return Action(None, False, AbilityId.STOP_STOP)
        return None

    def update(self, ai):
        """Read the same frame once for all home and mission defenders."""
        marching = set()
        for task in ai._macro_tasks:
            act = task.get("_act")
            if (task.get("action") == "combat" and not task.get("_disabled") and not task.get("_act_done")
                    and not task.get("withdrawing") and task.get("style") in {"attack", "clear"}
                    and getattr(act, "phase", None) == "fight" and act.style in {"attack", "clear"}):
                marching.update(act._tags)
        emergency = getattr(ai, "bench_emergency_defense_tags", ())
        marching.difference_update(emergency)
        # Remember only guards still idle after our STOP. On expiry even an
        # otherwise idle micro must run the usual station/hold logic once.
        if self.released:
            self.released = {u.tag for u in ai.units if u.tag in self.released and not u.orders
                             and u.tag not in marching and u.tag not in emergency and _mobile(u)}
        now = ai.time
        progress, active = {}, {}
        self.yielding.clear()
        if marching:
            guards = [u for u in ai.units if u.tag not in marching and u.tag not in emergency
                      and len(u.orders) == 1 and u.orders[0].ability.id in _HOLD and _mobile(u)]
            for unit in ai.units:
                if unit.tag not in marching or not _mobile(unit):
                    continue
                # A targeted shot, spell, wait for formation or transport is not a march.
                if not unit.orders or unit.orders[0].ability.id not in _ATTACK:
                    continue
                target = unit.orders[0].target
                if not hasattr(target, "x"):
                    continue
                opening = self._active.get(unit.tag)
                if opening and opening[0] > now:
                    if not visible_combat_enemies(ai, unit):
                        active[unit.tag] = opening
                        self.yielding.update(opening[1])
                    continue
                if not guards:
                    continue
                goal = Point2((target.x, target.y))
                if unit.distance_to(goal) < 4:
                    continue
                origin, since = self._progress.get(unit.tag, (unit.position, now))
                if unit.distance_to(origin) > 2.5 or now < since:
                    origin, since = unit.position, now
                if now - since < _STALL_SECONDS:
                    progress[unit.tag] = origin, since
                    continue
                blocked = set(_blockers(unit, goal, guards))
                if blocked and not visible_combat_enemies(ai, unit):
                    active[unit.tag] = now + _YIELD_SECONDS, blocked
                    self.yielding.update(blocked)
        self._progress, self._active = progress, active
