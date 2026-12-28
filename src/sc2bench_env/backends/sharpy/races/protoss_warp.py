"""Warp Gate conversion and home warp-in.

The game can convert Gateways after research. A build warpgate request
targets one additional conversion. New units warp near home.
"""
from __future__ import annotations

from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId
from sc2.ids.upgrade_id import UpgradeId
from sc2.position import Point2
from sharpy.plans.acts import ActBase

from sc2bench_env.backends.sharpy.combat_styles import unit_available_for_background
from sc2bench_env.backends.sharpy.races.base import owned_unit_count, owned_units
from sc2bench_env.backends.sharpy.state_reader import _visible_weapon_enemies
from sc2bench_env.catalog.knowledge import snapshot_has_ability
from sc2bench_env.backends.sharpy.resource_feedback import resource_shortfall

_POWER_RADIUS = 6.5
_WARP_CLEARANCE = .75  # space reserved around each warp-in center
_FREE_WARP_ABILITY = 4115


def _unit_resource_waiting(ai, unit_type):
    """Use live native costs when known; never guess a particular currency."""
    from math import isfinite

    supply_cost = getattr(ai, "calculate_supply_cost", None)
    supply_left = getattr(ai, "supply_left", None)
    if callable(supply_cost) and type(supply_left) in (int, float) and isfinite(supply_left):
        try:
            required = supply_cost(unit_type)
        except (AttributeError, KeyError, TypeError, ValueError):
            required = None
        if (type(required) in (int, float) and isfinite(required)
                and required > 0 and required > supply_left):
            return "supply"
    calculate = getattr(ai, "calculate_cost", None)
    if not callable(calculate):
        return "resources"
    try:
        cost = calculate(unit_type)
        return resource_shortfall(cost.minerals, cost.vespene,
                                  ai.minerals, ai.vespene) or "resources"
    except (AttributeError, KeyError, TypeError, ValueError):
        return "resources"


def warp_research_ready(ai) -> bool:
    return float(ai.already_pending_upgrade(UpgradeId.WARPGATERESEARCH)) >= 1


def home_warp_point(ai):
    """A powered point near home, away from units already on an outbound mission."""
    home = getattr(ai, "bench_group0_home_point", None) or getattr(ai, "start_location", None)
    if home is None:
        return None
    home = Point2(home)
    combat = set(getattr(ai, "bench_combat_tags", set()) or ())
    outbound = [unit.position for unit in getattr(ai, "units", []) if unit.tag in combat]
    pylons = [p for p in ai.structures(UnitTypeId.PYLON).ready if getattr(p, "is_ready", True)]

    def powered(point) -> bool:
        return any(pylon.distance_to(point) <= _POWER_RADIUS for pylon in pylons)

    def clear_of_outbound(point) -> bool:
        return all(point.distance_to(other) > 15 for other in outbound)

    candidates = [home]
    for pylon in pylons:
        candidates.append(pylon.position)
        candidates.append(pylon.position.towards(home, 2))
    pathable = getattr(ai, "in_pathing_grid", None)
    for point in candidates:
        if pathable is not None and not pathable(point):
            continue
        if powered(point) and clear_of_outbound(point):
            return point
    return None


def _alternate_warp_points(ai):
    """Sample across ready power fields when the home anchor is congested."""
    home = getattr(ai, "bench_group0_home_point", None) or getattr(ai, "start_location", None)
    if home is None:
        return
    pylons = sorted((p.position for p in ai.structures(UnitTypeId.PYLON).ready),
                    key=lambda p: p.distance_to(home))
    combat = getattr(ai, "bench_combat_tags", set()) or set()
    outbound = [u.position for u in ai.units if u.tag in combat]
    # Visit each field before trying another position in a crowded field.
    for offset in ((3, 0), (-3, 0), (0, 3), (0, -3), (3, 3), (-3, -3), (-3, 3), (3, -3)):
        for pylon in pylons:
            candidate = pylon.offset(offset)
            if all(candidate.distance_to(other) > 15 for other in outbound):
                yield candidate


def _warp_fire_zones(ai):
    """Check the same footprint for enemy fire and placement clearance."""
    values = getattr(getattr(ai, "knowledge", None), "unit_values", None) or getattr(ai, "unit_values", None)
    for enemy in _visible_weapon_enemies(ai):
        reach = enemy.ground_range
        # Sharpy includes Lock On in Cyclone range. Keep its basic weapon here.
        if values is not None and enemy.type_id != UnitTypeId.CYCLONE:
            reach = max(reach, values.ground_range(enemy))
        if reach > 0 and not any(b.name == "BLINDINGCLOUD" for b in getattr(enemy, "buffs", ())):
            yield enemy.position, reach + enemy.radius + _WARP_CLEARANCE


async def clear_warp_placement(ai, ability, point):
    """Native terrain/power placement plus live and same-frame unit space."""
    frame = getattr(getattr(ai, 'state', None), 'game_loop', 0)
    previous, reserved = getattr(ai, '_bench_warp_positions', (None, []))
    if previous != frame:
        reserved = []
    ai._bench_warp_positions = (frame, reserved)
    ground = [u for u in getattr(ai, 'units', ()) if not u.is_flying]
    ground.extend(u for u in getattr(ai, 'enemy_units', ())
                  if u.is_visible and not u.is_flying and not u.is_memory and not u.is_snapshot)
    blocked = getattr(ai, "_bench_rejected_warps", {})
    if blocked:
        ai._bench_rejected_warps = {p: expiry for p, expiry in blocked.items() if expiry > ai.time}
        reserved = [*reserved, *ai._bench_rejected_warps]

    def clear(candidate):
        return (all(candidate.distance_to(u.position) > float(u.radius) + _WARP_CLEARANCE for u in ground)
                and all(candidate.distance_to(other) >= 2 * _WARP_CLEARANCE for other in reserved))

    fire = tuple(_warp_fire_zones(ai))

    def exposed(candidate):
        return any(candidate.distance_to(origin) <= reach for origin, reach in fire)

    fallback = None
    candidates = []
    if point is not None:
        placement = await ai.find_placement(ability, near=point, max_distance=8,
                                           random_alternative=False, placement_step=1)
        if placement is not None:
            if clear(placement):
                if not exposed(placement):
                    return placement
                fallback = placement
            candidates = [point.offset((x,y)) for x in range(-8,9,2) for y in range(-8,9,2)
                          if x*x+y*y<=64 and clear(point.offset((x,y)))]
            candidates.sort(key=lambda p:p.distance_to(point))
    # One bounded native query for the local alternatives and other Pylons.
    for candidate in _alternate_warp_points(ai):
        if candidate not in candidates and clear(candidate):
            candidates.append(candidate)
            if len(candidates) >= 96:
                break
    if not candidates:
        return fallback
    allowed = await ai.can_place(ai._game_data.abilities[ability.value], candidates)
    for candidate, ok in zip(candidates, allowed):
        if ok:
            if not exposed(candidate):
                return candidate
            if fallback is None:
                fallback = candidate
    return fallback


class ActWarpGateConversion(ActBase):
    """One explicit build warpgate converts one Gateway."""

    def __init__(self, target_count: int):
        super().__init__()
        self.target_count = int(target_count)
        self.waiting_reason = None
        self._ordered_tags: set[int] = set()

    def _refresh_ordered(self) -> int:
        """Gateways this act already told to morph, until they leave the Gateway set."""
        gates = {int(gate.tag) for gate in self.ai.structures(UnitTypeId.GATEWAY).ready}
        self._ordered_tags = {int(tag) for tag in self._ordered_tags if int(tag) in gates}
        return len(self._ordered_tags)

    def reserve_pending_sources(self) -> None:
        """Hold a Gateway after its paid queue so a later train cannot refill it."""
        tags = getattr(self.ai, "bench_warp_reserve_tags", None)
        if not isinstance(tags, set):
            tags = set()
            self.ai.bench_warp_reserve_tags = tags
        done = int(self.ai.structures(UnitTypeId.WARPGATE).amount)
        self._refresh_ordered()
        for tag in self._ordered_tags:
            tags.add(int(tag))
        need = max(0, int(self.target_count) - done)
        if need <= 0:
            return
        used = set(getattr(self.ai, "unit_tags_received_action", set()) or ())
        held = sum(1 for tag in tags if any(
            int(gate.tag) == int(tag) for gate in self.ai.structures(UnitTypeId.GATEWAY).ready
        ))
        if held >= need:
            return
        candidates = list(self.ai.structures(UnitTypeId.GATEWAY).ready)
        idle = [
            gate for gate in candidates
            if gate.tag not in used and gate.tag not in tags and not (getattr(gate, "orders", None) or [])
        ]
        busy = [
            gate for gate in candidates
            if gate.tag not in used and gate.tag not in tags and (getattr(gate, "orders", None) or [])
        ]
        for gate in idle + busy:
            tags.add(int(gate.tag))
            held += 1
            if held >= need:
                break

    async def execute(self) -> bool:
        self.waiting_reason = None
        done = int(self.ai.structures(UnitTypeId.WARPGATE).amount)
        in_flight = self._refresh_ordered()
        if done >= self.target_count:
            return True
        if done + in_flight >= self.target_count:
            self.waiting_reason = "waiting_for_queue"
            return False
        if not warp_research_ready(self.ai):
            self.waiting_reason = "prerequisite:warp_gate"
            return False
        used = set(getattr(self.ai, "unit_tags_received_action", set()) or ())
        reserved = set(getattr(self.ai, "bench_warp_reserve_tags", set()) or ())
        idle = [
            gate for gate in self.ai.structures(UnitTypeId.GATEWAY).ready
            if gate.tag not in used
            and int(gate.tag) not in self._ordered_tags
            and not (getattr(gate, "orders", None) or [])
        ]
        # Prefer gateways already reserved for this earlier morph request.
        preferred = [gate for gate in idle if gate.tag in reserved] or idle
        if not preferred:
            busy_reserved = [
                gate for gate in self.ai.structures(UnitTypeId.GATEWAY).ready
                if gate.tag in reserved and (getattr(gate, "orders", None) or [])
            ]
            if busy_reserved:
                self.waiting_reason = "waiting_for_queue"
            elif list(self.ai.structures(UnitTypeId.GATEWAY).ready):
                self.waiting_reason = "source_unit_reserved"
            else:
                self.waiting_reason = "source_unit_unavailable"
            return False
        gate = preferred[0]
        ability_ids = (await _raw_ability_ids(self.ai, [gate])).get(int(gate.tag), set())
        if _FREE_WARP_ABILITY in ability_ids:
            await _issue_raw_ability(self.ai, gate, _FREE_WARP_ABILITY)
            self._ordered_tags.add(int(gate.tag))
            reserved.discard(int(gate.tag))
            return done + 1 + in_flight >= self.target_count
        minerals, gas = _first_conversion_price()
        if int(self.ai.minerals) < minerals or int(self.ai.vespene) < gas:
            self.waiting_reason = resource_shortfall(minerals, gas, self.ai.minerals, self.ai.vespene) or "resources"
            return False
        gate(AbilityId.MORPH_WARPGATE)
        self._ordered_tags.add(int(gate.tag))
        reserved.discard(int(gate.tag))
        return False


class ActGatewayTrain(ActBase):
    """Train at an idle Gateway, or warp from a ready Warp Gate near home."""

    def __init__(self, unit_type, target_count: int):
        super().__init__()
        self.unit_type = unit_type
        self.target_count = int(target_count)
        self.waiting_reason = None

    async def execute(self) -> bool:
        self.waiting_reason = None
        # BurnySC2 already includes unfinished warp-ins in already_pending.
        # Loaded units have no build progress and still count as completed.
        owned = sum(1 for u in owned_units(self.ai, self.unit_type) if getattr(u, "is_ready", True))
        pending = float(self.ai.already_pending(self.unit_type))
        if owned + pending >= self.target_count:
            return True
        used = set(getattr(self.ai, "unit_tags_received_action", set()) or ())
        reserved = set(getattr(self.ai, "bench_warp_reserve_tags", set()) or ())
        gateways = [
            gate for gate in self.ai.structures(UnitTypeId.GATEWAY).ready.idle
            if gate.tag not in used and int(gate.tag) not in reserved
        ]
        powered = [gate for gate in gateways if getattr(gate, "is_powered", True)]
        if powered and self.ai.can_afford(self.unit_type):
            powered[0].train(self.unit_type)
            return owned + pending + 1 >= self.target_count
        warpgates = [
            gate for gate in self.ai.structures(UnitTypeId.WARPGATE).ready
            if gate.tag not in used
        ]
        all_unpowered = bool(gateways or warpgates) and not any(
            getattr(gate, 'is_powered', True) for gate in gateways + warpgates)
        warpgates = [gate for gate in warpgates if getattr(gate, 'is_powered', True)]
        if all_unpowered:
            self.waiting_reason = 'unpowered'
            return False
        if not warpgates:
            any_producer = bool(list(self.ai.structures(UnitTypeId.GATEWAY).ready) or list(self.ai.structures(UnitTypeId.WARPGATE).ready))
            if powered:
                self.waiting_reason = _unit_resource_waiting(self.ai, self.unit_type)
            elif any_producer:
                self.waiting_reason = "producer_busy"
            return False
        if not self.ai.can_afford(self.unit_type):
            self.waiting_reason = _unit_resource_waiting(self.ai, self.unit_type)
            return False
        ready = await _ready_warpgates(self.ai, warpgates)
        if ready is None:
            self.waiting_reason = "warpgate_readiness_unknown"
            return False
        if not ready:
            self.waiting_reason = "warpgate_cooldown"
            return False
        point = home_warp_point(self.ai)
        if not self.ai.can_afford(self.unit_type):
            self.waiting_reason = _unit_resource_waiting(self.ai, self.unit_type)
            return False
        from sc2.data import warpgate_abilities
        creation = self.ai._game_data.units[self.unit_type.value].creation_ability.id
        ability = warpgate_abilities[creation]
        # A generic "some warp ability exists" check is not permission to
        # issue this unit's warp during its cooldown.
        available = await _raw_ability_ids(self.ai, ready)
        charged = [gate for gate in ready if ability.value in available.get(int(gate.tag), set())]
        if not charged:
            self.waiting_reason = "warpgate_cooldown"
            return False
        placement = await clear_warp_placement(self.ai, ability, point)
        if placement is None:
            self.waiting_reason = "no_powered_warp_location"
            return False
        issued = charged[0].warp_in(self.unit_type, placement)
        if issued is not False:
            self.ai._bench_warp_positions[1].append(placement)
        return owned + pending + 1 >= self.target_count


class ActArchonMerge(ActBase):
    """Merge two free templar. A lost source fails the task."""

    def __init__(self, target_count: int):
        super().__init__()
        self.target_count = int(target_count)
        self.waiting_reason = None
        self.failure_reason = None
        self._locked: tuple = ()
        self._archons_before: set = set()

    def reserve_pending_sources(self) -> None:
        """Keep the outstanding merge's sources out of later combat assignments."""
        tags = getattr(self.ai, "bench_morph_tags", None)
        if not isinstance(tags, set):
            tags = self.ai.bench_morph_tags = set()
        need = 2 * max(0, self.target_count - owned_unit_count(self.ai, UnitTypeId.ARCHON))
        if not need:
            return
        held = 0
        for unit in _templar(self.ai):
            if unit.tag in self._locked or unit.tag in tags or unit_available_for_background(unit, self.ai, require_group0=True):
                tags.add(int(unit.tag))
                held += 1
                if held >= need:
                    break

    async def execute(self) -> bool:
        self.waiting_reason = None
        if self.failure_reason:
            return True
        done = owned_unit_count(self.ai, UnitTypeId.ARCHON)
        if done >= self.target_count:
            return True
        templar = _templar(self.ai)
        if self._locked:
            archons = {unit.tag for unit in owned_units(self.ai, UnitTypeId.ARCHON)}
            if archons - self._archons_before:
                self._locked = ()
            else:
                alive = {unit.tag for unit in templar}
                if any(tag not in alive for tag in self._locked):
                    self.failure_reason = "source_unit_lost"
                    return True
                return False
        free = [unit for unit in templar if unit_available_for_background(unit, self.ai, require_group0=True)]
        if len(free) < 2:
            reserved = [unit for unit in templar if unit.tag in set(getattr(self.ai, "bench_combat_tags", set()) or ())]
            self.waiting_reason = "source_unit_reserved" if reserved else "source_unit_unavailable"
            return False
        first, second = free[0], free[1]
        self._archons_before = {unit.tag for unit in owned_units(self.ai, UnitTypeId.ARCHON)}
        from s2clientprotocol import raw_pb2 as raw_pb
        from s2clientprotocol import sc2api_pb2 as sc_pb

        command = raw_pb.ActionRawUnitCommand(
            ability_id=AbilityId.MORPH_ARCHON.value,
            unit_tags=[int(first.tag), int(second.tag)], queue_command=False,
        )
        response = await self.ai.client._execute(
            action=sc_pb.RequestAction(actions=[sc_pb.Action(action_raw=raw_pb.ActionRaw(unit_command=command))])
        )
        if any(int(result) != 1 for result in response.action.result):
            self.failure_reason = "merge_command_rejected"
            return True
        self._locked = (first.tag, second.tag)
        used = getattr(self.ai, "unit_tags_received_action", None)
        if used is not None:
            used.update(self._locked)
        tags = getattr(self.ai, "bench_group0_tags", None)
        if tags is not None:
            tags.difference_update(self._locked)
        return False


class PlanWarpGateStatus(ActBase):
    """Record warp-gate cooldown. This does not morph or warp."""

    async def execute(self) -> bool:
        gates = list(self.ai.structures(UnitTypeId.WARPGATE).ready)
        if not gates:
            self.ai.bench_warpgate_status = {"total": 0, "ready": 0, "cooling": 0}
            return True
        powered = [gate for gate in gates if getattr(gate, 'is_powered', True)]
        unpowered = len(gates) - len(powered)
        ready = await _ready_warpgates(self.ai, powered) if powered else []
        if ready is None:
            self.ai.bench_warpgate_status = {"total": len(gates), "ready": None, "cooling": None, 'unpowered': unpowered}
            return True
        ready_tags = {gate.tag for gate in ready}
        self.ai.bench_warpgate_status = {
            "total": len(gates),
            "ready": len(ready_tags),
            "cooling": len(powered) - len(ready_tags),
            'unpowered': unpowered,
        }
        return True


def _templar(ai):
    found = list(ai.units(UnitTypeId.HIGHTEMPLAR).ready)
    found.extend(ai.units(UnitTypeId.DARKTEMPLAR).ready)
    return found


async def _ready_warpgates(ai, gates):
    named = await _named_abilities(ai, gates)
    if named is None:
        return None
    ready = [gate for gate, names in named
             if any("WARPGATETRAIN" in name or "TRAINWARP" in name for name in names)]
    # If no warp ability is available and even a basic Zealot is unaffordable,
    # the query does not establish whether the gate is cooling down.
    affordable = getattr(ai, "can_afford", None)
    if not ready and callable(affordable) and not affordable(UnitTypeId.ZEALOT):
        return None
    return ready


def _first_conversion_price() -> tuple:
    """Catalog price. The ability table repeats the Gateway's 150 minerals."""
    from sc2bench_env.catalog.registry import get_target

    spec = get_target("warpgate", race="protoss")
    if spec is None:
        return 0, 0
    return int(spec.minerals), int(spec.vespene)


async def _raw_ability_ids(ai, units) -> dict:
    """Ability ids without constructing AbilityId. 4115 is absent from that enum."""
    from s2clientprotocol import query_pb2 as query_pb

    units = list(units)
    client = getattr(ai, "client", None)
    if client is None or not units:
        return {}
    try:
        result = await client._execute(
            query=query_pb.RequestQuery(
                abilities=(
                    query_pb.RequestQueryAvailableAbilities(unit_tag=unit.tag) for unit in units
                ),
                ignore_resource_requirements=False,
            )
        )
    except Exception:
        return {}
    found = {}
    for row in result.query.abilities:
        found[int(row.unit_tag)] = {int(item.ability_id) for item in row.abilities}
    return found


async def _issue_raw_ability(ai, unit, ability_id: int) -> None:
    from s2clientprotocol import raw_pb2 as raw_pb
    from s2clientprotocol import sc2api_pb2 as sc_pb

    command = raw_pb.ActionRawUnitCommand(
        ability_id=int(ability_id),
        unit_tags=[int(unit.tag)],
        queue_command=False,
    )
    await ai.client._execute(
        action=sc_pb.RequestAction(
            actions=[sc_pb.Action(action_raw=raw_pb.ActionRaw(unit_command=command))]
        )
    )
    used = getattr(ai, "unit_tags_received_action", None)
    if used is not None:
        used.add(unit.tag)


async def _named_abilities(ai, gates):
    gates = list(gates)
    try:
        available = await ai.get_available_abilities(gates, ignore_resource_requirements=False)
    except Exception:
        return None
    if isinstance(available, dict):
        rows = [available.get(gate.tag, []) for gate in gates]
    else:
        rows = list(available or [])
    if len(rows) != len(gates):
        return None
    named = []
    for gate, abilities in zip(gates, rows):
        names = {getattr(ability, "name", str(ability)) for ability in abilities or []}
        named.append((gate, names))
    return named


def first_conversion_is_explicit() -> bool:
    """Check for the separate free switch, independent of native auto-conversion."""
    return snapshot_has_ability("MorphBuildingGatewayWarpGateFree")
