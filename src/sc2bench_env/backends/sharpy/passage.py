"""Let a stalled ground march pass a friendly station using native collision avoidance."""
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sharpy.combat import Action, NoAction
from sharpy.plans.acts.act_base import build_commands

from .combat_styles import visible_combat_enemies


_HOLD = {AbilityId.HOLDPOSITION, AbilityId.HOLDPOSITION_HOLD}
_ATTACK = {AbilityId.ATTACK, AbilityId.ATTACK_ATTACK}
_MOVE = {AbilityId.MOVE, AbilityId.MOVE_MOVE}
_GAS_BUILD = {AbilityId.TERRANBUILD_REFINERY, AbilityId.PROTOSSBUILD_ASSIMILATOR, AbilityId.ZERGBUILD_EXTRACTOR}
_DEPLOYED = {UnitTypeId.SIEGETANKSIEGED, UnitTypeId.LURKERMPBURROWED, UnitTypeId.WIDOWMINEBURROWED}
_STALL_SECONDS = 2.5
_YIELD_SECONDS = 3.0
_BUILDER_STALL_SECONDS = 1.0
_BUILDER_PROGRESS = 1.5


def _mobile(unit):
    return (unit.type_id not in _DEPLOYED and not unit.is_flying and not unit.is_burrowed and not unit.is_structure
            and unit.movement_speed > 0 and unit.weapon_cooldown <= 0)


def can_yield_station(ai, unit):
    return (_mobile(unit) and unit.tag not in getattr(ai, "bench_emergency_defense_tags", ())
            and unit.tag not in getattr(ai, "unit_tags_received_action", ()))


def _blockers(mover, goal, guards, *, margin=1):
    """Only release the rows across the next few steps, not the whole station."""
    dx, dy = goal.x - mover.position.x, goal.y - mover.position.y
    length = (dx * dx + dy * dy) ** .5
    dx, dy = dx / length, dy / length
    for guard in guards:
        x, y = guard.position.x - mover.position.x, guard.position.y - mover.position.y
        width = mover.radius + guard.radius + margin
        if -guard.radius <= x * dx + y * dy <= min(length, 6) and abs(x * dy - y * dx) <= width:
            yield guard.tag


class ArmyPassage:
    def __init__(self):
        self._progress = {}
        self._active = {}
        self._builders = {}
        self.yielding = set()
        self.released = set()

    def yield_station(self, ai, unit):
        """Release hold once. Idle defenders can be nudged aside by the game."""
        if not can_yield_station(ai, unit):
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
        joining = set()
        for task in ai._macro_tasks:
            act = task.get("_act")
            if (task.get("action") == "combat" and not task.get("_disabled") and not task.get("_act_done")
                    and not task.get("withdrawing") and task.get("style") in {"attack", "clear"}
                    and getattr(act, "phase", None) == "fight" and act.style in {"attack", "clear"}):
                marching.update(act._tags)
                joining.update(getattr(act, "_joining_tags", ()))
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
        # A native build order can outlive its macro builder tag. Follow
        # progress toward this particular site until construction starts.
        builders = {}
        for worker in getattr(ai, "workers", ()):
            if not worker.orders or worker.orders[0].ability.id not in build_commands:
                continue
            target = worker.orders[0].target
            if worker.orders[0].ability.id in _GAS_BUILD:
                geyser = next((g for g in ai.vespene_geyser if g.tag == target), None)
                if geyser is None:
                    continue
                site = geyser.position
            elif hasattr(target, "x"):
                site = Point2((target.x, target.y))
            else:
                continue
            if worker.distance_to(site) < 3 or any(
                not b.is_flying and b.distance_to(site) < .1 for b in getattr(ai, "structures", ())
            ):
                continue
            key = (worker.tag, site)
            origin, since, until = self._builders.get(key, (worker.position, now, 0))
            if worker.distance_to(origin) > _BUILDER_PROGRESS or now < since:
                origin, since = worker.position, now
            # Let a blocked worker pass the next rows as it starts moving.
            # A worker walking normally never opens a passage.
            if now - since >= _BUILDER_STALL_SECONDS:
                until = now + _YIELD_SECONDS
            builders[key] = origin, since, until
            if now >= until:
                continue
            guards = (u for u in ai.units
                      if (u.tag in self.released or (len(u.orders) == 1 and u.orders[0].ability.id in _HOLD))
                      and u.tag not in marching and u.tag not in emergency and _mobile(u))
            self.yielding.update(_blockers(worker, site, guards, margin=1.5))
        self._builders = builders
        if marching:
            guards = [u for u in ai.units if u.tag not in marching and u.tag not in emergency
                      and len(u.orders) == 1 and u.orders[0].ability.id in _HOLD and _mobile(u)]
            def corridor(mover, goal):
                if mover.tag not in joining:
                    return set(_blockers(mover, goal, guards))
                # A reinforcement can spawn surrounded by multiple rows.
                # Let the adjacent row absorb the initial sideways nudge.
                return set(_blockers(mover, goal, guards, margin=1.5)) | {
                    u.tag for u in guards if mover.distance_to(u) < mover.radius + u.radius + 1
                }

            for unit in ai.units:
                if unit.tag not in marching or not _mobile(unit):
                    continue
                # A targeted shot, spell, wait for formation or transport is not a march.
                if not unit.orders:
                    continue
                ability = unit.orders[0].ability.id
                # Regroup uses MOVE. Ignore all other ordinary movement,
                # including tactical repositioning and formation waits.
                if ability not in _ATTACK and not (ability in _MOVE and unit.tag in joining):
                    continue
                target = unit.orders[0].target
                if not hasattr(target, "x"):
                    continue
                goal = Point2((target.x, target.y))
                if unit.distance_to(goal) < (10 if ability in _MOVE else 4):
                    continue
                opening = self._active.get(unit.tag)
                if opening and opening[0] > now:
                    if not visible_combat_enemies(ai, unit):
                        if unit.tag in joining:
                            opening[1].update(corridor(unit, goal))
                        active[unit.tag] = opening
                        self.yielding.update(opening[1])
                    continue
                if not guards:
                    continue
                origin, since = self._progress.get(unit.tag, (unit.position, now))
                if unit.distance_to(origin) > 2.5 or now < since:
                    origin, since = unit.position, now
                if now - since < _STALL_SECONDS:
                    progress[unit.tag] = origin, since
                    continue
                blocked = corridor(unit, goal)
                if blocked and not visible_combat_enemies(ai, unit):
                    active[unit.tag] = now + _YIELD_SECONDS, blocked
                    self.yielding.update(blocked)
        self._progress, self._active = progress, active
