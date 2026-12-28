"""Ground traffic through friendly stations."""
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.position import Point2
from sharpy.combat import Action, NoAction
from sharpy.plans.acts.act_base import build_commands

from .combat_styles import visible_combat_enemies
from .gather import HOME_GATHER_EDGE, TERRAN_RALLY_UNITS, _rally_order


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


def _opens_lane(ai, unit, goal, candidates, *, allow_pair=False):
    """Only pack idle tanks whose footprints actually seal the route."""
    from sc2pathlib import PathFinder

    grid = ai.game_info.pathing_grid.data_numpy.T
    cell = round if unit.radius > .5 else int
    start = tuple(cell(x) for x in unit.position)
    end = tuple(cell(x) for x in goal)
    if any(not (0 <= x < grid.shape[0] and 0 <= y < grid.shape[1]) for x, y in (start, end)):
        return ()

    def connected(cells):
        # Large units need clearance on both sides of a grid corner.
        if unit.radius > .5:
            cells = cells.copy()
            cells[1:, 1:] &= cells[:-1, :-1] & cells[1:, :-1] & cells[:-1, 1:]
        return bool(PathFinder(cells).find_path(start, end, distance_from_target=4)[0])

    def clear_footprint(trial, tank):
        x, y = map(int, tank.position)
        for i in range(max(x - 1, 0), min(x + 2, grid.shape[0])):
            for j in range(max(y - 1, 0), min(y + 2, grid.shape[1])):
                if tank.distance_to(Point2((i + .5, j + .5))) < tank.radius:
                    trial[i, j] = 1

    if connected(grid):
        return ()
    for tank in candidates:
        trial = grid.copy()
        clear_footprint(trial, tank)
        if connected(trial):
            return (tank,)
    # Two adjacent footprints can seal the same ramp to a tank even
    # though infantry can get through. Keep the rest of the line deployed.
    if allow_pair:
        for i, tank in enumerate(candidates):
            for other in candidates[:i]:
                if tank.distance_to(other) > tank.radius + other.radius + 2 * unit.radius:
                    continue
                trial = grid.copy()
                clear_footprint(trial, tank)
                clear_footprint(trial, other)
                if connected(trial):
                    return (tank, other)
    return ()


class ArmyPassage:
    def __init__(self):
        self._progress = {}
        self._active = {}
        self._builders = {}
        self._approaches = {}
        self._lanes = {}
        self._open_now = set()
        self.yielding = set()
        self.released = set()

    def approach(self, unit, goal):
        # Remember intent even if SC2 drops an unreachable native move.
        if unit.distance_to(goal) >= 9 and _mobile(unit):
            self._approaches[unit.tag] = goal

    def _request_lane(self, ai, unit, goal, *, outbound=False):
        # A trailing tank may be trapped behind one more footprint after
        # the front clears. Never open a second pair in the same area.
        nearby = sum(unit.distance_to(pos) < 16 for pos, _ in self._lanes.values())
        if nearby and (not outbound or nearby >= 3):
            return
        parked = [u for u in ai.units if u.type_id == UnitTypeId.SIEGETANKSIEGED
                  and u.distance_to(unit) < 16 and not u.orders and u.weapon_cooldown <= 0
                  and u.tag not in getattr(ai, "bench_emergency_defense_tags", ())
                  and not visible_combat_enemies(ai, u)]
        if parked:
            parked.sort(key=lambda u: u.distance_to(goal))
            opening = _opens_lane(ai, unit, goal, parked, allow_pair=outbound and not nearby)
            for tank in opening:
                self._lanes[tank.tag] = tank.position, ai.time + 2 * _YIELD_SECONDS
                self._open_now.add(tank.tag)

    def open_lane(self, unit):
        """Only a quiet station may yield. Mobile tanks can be nudged aside."""
        if unit.tag not in self._lanes or unit.weapon_cooldown > 0:
            return None
        if unit.type_id == UnitTypeId.SIEGETANKSIEGED and not unit.orders and unit.tag in self._open_now:
            self._open_now.discard(unit.tag)
            return Action(None, False, AbilityId.UNSIEGE_UNSIEGE)
        if unit.type_id == UnitTypeId.SIEGETANK and not unit.orders:
            return NoAction()
        return None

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
        # A mobile guard can give way for several seconds. Packing up requires
        # a live obstruction and a quiet guard in the same controller update.
        self._open_now.clear()
        self._lanes = {tag: lane for tag, lane in self._lanes.items() if lane[1] > ai.time}
        approaches, self._approaches = self._approaches, {}
        marching = set()
        attack_zones = {}
        joining = set()
        for task in ai._macro_tasks:
            act = task.get("_act")
            if (task.get("action") == "combat" and not task.get("_disabled") and not task.get("_act_done")
                    and not task.get("withdrawing") and task.get("style") in {"attack", "clear"}
                    and getattr(act, "phase", None) == "fight" and act.style in {"attack", "clear"}):
                marching.update(act._tags)
                if act.style == "attack":
                    attack_zones.update(dict.fromkeys(act._tags, getattr(act, "zone_id", None)))
                joining.update(getattr(act, "_joining_tags", ()))
        emergency = getattr(ai, "bench_emergency_defense_tags", ())
        # Production rallies can be stuck behind Hold just like reinforcements.
        # Include only units still following the actual home rally order.
        arrivals = set()
        home = getattr(ai, "bench_group0_home_point", None)
        assigned = getattr(ai, "bench_combat_tags", ())
        if home is not None:
            arrivals = {u.tag for u in ai.units if u.type_id in TERRAN_RALLY_UNITS
                        and u.tag not in assigned and u.tag not in emergency
                        and u.distance_to(home) <= HOME_GATHER_EDGE + 3 and _rally_order(u, home)}
            marching.update(arrivals)
            joining.update(arrivals)
        marching.difference_update(emergency)
        if emergency:
            # A responding tank can be boxed in by the idle home screen.
            # Only its stalled attack-move can open a path, never a formation move.
            joining.difference_update(emergency)
            marching.update(u.tag for u in ai.units if u.tag in emergency and u.type_id == UnitTypeId.SIEGETANK)
        marching.update(approaches)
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
                if mover.tag in arrivals:
                    idle = (u for u in guards if u.tag not in assigned)
                    return set(_blockers(mover, goal, idle, margin=1.5))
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
                goal = approaches.get(unit.tag)
                outbound = False
                key = unit.tag
                if goal is None:
                    attack_tank = (unit.type_id == UnitTypeId.SIEGETANK and unit.tag in attack_zones
                                   and unit.tag not in emergency)
                    if attack_tank:
                        # Intermediate pathing waypoints vary even at a standstill.
                        key = (unit.tag, attack_zones[unit.tag])
                    if not unit.orders:
                        # SC2 can drop an unreachable attack-move. Remember
                        # the stall briefly, but only act on a live order.
                        last = self._progress.get(key)
                        if attack_tank and last and now - last[1] < _STALL_SECONDS + 1:
                            progress[key] = last
                        continue
                    ability = unit.orders[0].ability.id
                    if ability not in _ATTACK and not (ability in _MOVE and unit.tag in joining):
                        continue
                    target = unit.orders[0].target
                    if not hasattr(target, "x"):
                        continue
                    goal = Point2((target.x, target.y))
                    if unit.distance_to(goal) < (10 if ability in _MOVE and unit.tag not in arrivals else 4):
                        continue
                    outbound = attack_tank and ability in _ATTACK
                elif unit.distance_to(goal) < 9 or visible_combat_enemies(ai, unit):
                    continue
                opening = self._active.get(unit.tag)
                if opening and opening[0] > now:
                    if not visible_combat_enemies(ai, unit):
                        if unit.tag in joining:
                            opening[1].update(corridor(unit, goal))
                        active[unit.tag] = opening
                        self.yielding.update(opening[1])
                    continue
                if not guards and unit.tag not in approaches and not outbound:
                    continue
                origin, since, previous = self._progress.get(key, (unit.position, now, goal))
                if (unit.distance_to(origin) > 2.5 or now < since
                        or (unit.tag in approaches and goal.distance_to(previous) > 2)):
                    origin, since = unit.position, now
                if now - since < _STALL_SECONDS:
                    progress[key] = origin, since, goal
                    continue
                if unit.tag in approaches or (outbound and not visible_combat_enemies(ai, unit)):
                    self._request_lane(ai, unit, goal, outbound=outbound)
                blocked = corridor(unit, goal)
                if blocked and not visible_combat_enemies(ai, unit):
                    active[unit.tag] = now + _YIELD_SECONDS, blocked
                    self.yielding.update(blocked)
        self._progress, self._active = progress, active
