"""First-edition engineering defaults for combat missions.

Confirmed behavioral boundaries live in PLATFORM_PLAN §3.2.
These are reproducible initial defaults, not empirically optimal SC2 values.
Behavioral acceptance still requires real combat scenarios. PROVISIONAL names
are retained for compatibility with existing callers.
"""
from __future__ import annotations

from math import isfinite

from sharpy.combat.move_type import MoveType
from sc2.ids.unit_typeid import UnitTypeId


PROVISIONAL_DEFEND_LEASH = 1.25  # × zone radius
TRANSPORT_STANDOFF = 8.0
TRANSPORT_MIN_TRAVEL = 24.0
TRANSPORT_CONTACT_RADIUS = 15.0
PROVISIONAL_WITHDRAW_ARRIVAL = 10.0
DROP_LOAD_TIMEOUT_SECONDS = 10.0
DROP_UNLOAD_TIMEOUT_SECONDS = 10.0
TARGET_CLEAR_CONFIRM_SECONDS = 3.0
# Attack marches stay with the slower part of the army. A small cohort left
# far behind does not freeze everyone else.
MARCH_MAX_AHEAD = 8.0
MARCH_STRAGGLER_GAP = 22.0
MARCH_SLOW_SPEED_RATIO = 1.35
MARCH_SLOW_SHARE_KEEP = 0.25
MARCH_STALL_SECONDS = 6.0
MARCH_STALL_RADIUS = 2.5
# Any soldier this close to a visible enemy is already in the fight.
MARCH_CONTACT_RADIUS = 12.0
DEFEND_DEPLOY_RADIUS = 5.0


def visible_combat_enemies(ai, unit, group_units=(), *, unit_values=None):
    """Visible contact in this unit's or its nearby combat allies' sight.

    Distant scouting vision must not pull a stationed army across the map.
    """
    from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon

    anchors = [unit] + [ally for ally in group_units
                        if ally.tag != unit.tag and unit.distance_to(ally) <= 7]
    def reach(ally, enemy):
        sight = float(getattr(ally, "sight_range", MARCH_CONTACT_RADIUS))
        # A spotter can reveal a target beyond the attacker's own sight.
        # Already shootable enemies must not cause a stationary tank to leave.
        if unit_values is None:
            return sight
        # Long-range enemy fire is local contact even outside our sight and
        # weapon range. Spell-range overrides alone must not release a station.
        enemy_reach = float(unit_values.real_range(enemy, ally)) if has_active_weapon(enemy) else 0.0
        return max(sight, float(unit_values.real_range(ally, enemy)), enemy_reach)

    if len(anchors) > 1 and unit_values is not None and getattr(getattr(ai, "bridge", None), "companions", None):
        state = getattr(ai, "state", None)
        enemies = getattr(ai, "all_enemy_units", None)
        if state is not None and enemies:
            return _versus_group_contacts(ai, state, enemies, unit_values, anchors, reach)
    return [enemy for enemy in getattr(ai, "all_enemy_units", ()) or ()
            if getattr(enemy, "is_visible", False)
            and not getattr(enemy, "is_snapshot", False)
            and not getattr(enemy, "is_memory", False)
            and any(ally.distance_to(enemy) <= reach(ally, enemy)
                    for ally in anchors)]


def _versus_group_contacts(ai, state, enemies, unit_values, anchors, reach):
    """Reuse direct contacts within one player's observation, never the group decision."""
    frame = getattr(ai, "_frame_direct_contacts", None)
    if frame is None or frame[0] is not state or frame[1] is not enemies or frame[2] is not unit_values:
        visible = [e for e in enemies if getattr(e, "is_visible", False)
                   and not getattr(e, "is_snapshot", False) and not getattr(e, "is_memory", False)]
        frame = ai._frame_direct_contacts = (state, enemies, unit_values, visible, {})

    visible, contacts = frame[3:]
    if not visible:
        return []
    seen = set()
    for ally in anchors:
        if ally.tag not in contacts:
            contacts[ally.tag] = tuple(i for i, enemy in enumerate(visible)
                                       if ally.distance_to(enemy) <= reach(ally, enemy))
        seen.update(contacts[ally.tag])
    # Keep the engine's ordering for target selection, including equal-priority ties.
    return [visible[i] for i in sorted(seen)]


def at_defend_station(micro, unit, radius: float = DEFEND_DEPLOY_RADIUS) -> bool:
    """True only after a fixed-defense mission member reaches its hold point."""
    if getattr(micro, "move_type", None) in {MoveType.DefensiveRetreat, MoveType.PanicRetreat}:
        return False
    rules = getattr(micro, "rules", None)
    point = getattr(rules, "return_point", None)
    if not bool(getattr(rules, "hold_position", False)) or point is None:
        return False
    boundary=getattr(rules,'boundary',None)
    if callable(boundary) and not boundary(unit.position):
        return False
    if getattr(rules, 'compact_station', False):
        arrive = getattr(rules, 'at_station', None)
        if callable(arrive):
            return arrive(unit, group_units=getattr(getattr(micro, 'group', None), 'units', ()))
    try:
        return float(unit.distance_to(point)) <= float(radius)
    except (AttributeError, TypeError, ValueError):
        return False


def unit_available_for_background(unit, ai, *, require_group0: bool) -> bool:
    """A free home unit for a morph or similar conversion.

    Queens pass require_group0 False: they are not army group_0 members, but a
    queen already sent out, scouting, or acting this frame is not taken.
    Army morphs pass require_group0 True so an outbound unit stays outbound.
    """
    if unit is None or not getattr(unit, "is_ready", False) or getattr(unit, "is_hallucination", False):
        return False
    tag = unit.tag
    if tag in set(getattr(ai, "unit_tags_received_action", set()) or ()):
        return False
    if tag in set(getattr(ai, "bench_combat_tags", set()) or ()):
        return False
    if tag in set(getattr(ai, "bench_bunker_tags", set()) or ()):
        return False
    group0 = getattr(ai, "bench_group0_tags", None)
    roles = getattr(ai, "roles", None)
    type_name = str(getattr(getattr(unit, "type_id", None), "name", ""))
    overlord = type_name in {"OVERLORD", "OVERLORDTRANSPORT"}
    if roles is not None:
        from sharpy.managers.core.roles import UnitTask

        # Home group_0 members are marked Reserved by gathering. That mark
        # means they are still at home, so an army morph may use them.
        # An overlord's Reserved role is position management, not a morph lock.
        blocked = [UnitTask.Scouting, UnitTask.Attacking, UnitTask.Defending, UnitTask.Fighting]
        if not overlord and not (require_group0 and group0 is not None and tag in group0):
            blocked.append(UnitTask.Reserved)
        if any(roles.is_in_role(role, unit) for role in blocked):
            return False
    if require_group0 and (group0 is None or tag not in group0):
        return False
    orders = getattr(unit, "orders", None) or []
    if overlord:
        return not any(not _positioning_order(order) for order in orders)
    if require_group0 and orders and all(_stationary_order(order) for order in orders):
        allies = [ally for ally in getattr(ai, 'units', ()) if ally.tag != tag
                  and ally.tag in group0 and unit.distance_to(ally) <= 7]
        values = getattr(getattr(ai, 'knowledge', None), 'unit_values', None)
        return not visible_combat_enemies(ai, unit, allies, unit_values=values)
    return not orders


def _stationary_order(order) -> bool:
    ability = getattr(order, 'ability', None)
    token = getattr(ability, 'id', ability)
    return str(getattr(token, 'name', token) or '').upper().startswith(('HOLDPOSITION', 'STOP'))


def _positioning_order(order) -> bool:
    """A move or attack-move used to stand an overlord in place."""
    ability = getattr(order, "ability", None)
    token = getattr(ability, "id", ability)
    label = str(getattr(token, "name", token) or "").upper()
    return label.startswith("MOVE") or label.startswith("ATTACK") or _stationary_order(order)


def available_for_mission(unit, roles, reserved_tags) -> bool:
    """One availability rule shared by real binding and Observation counts."""
    from sharpy.managers.core.roles import UnitTask

    if unit.tag in reserved_tags or unit.is_structure or not unit.is_ready or getattr(unit, "is_hallucination", False):
        return False
    if roles is None:
        return True
    if unit.tag in getattr(getattr(roles, "ai", None), "bench_group0_tags", set()):
        return not roles.is_in_role(UnitTask.Scouting, unit)
    blocked = [UnitTask.Attacking, UnitTask.Defending, UnitTask.Fighting, UnitTask.Scouting]
    # Sharpy reserves peace units every frame to exclude automatic defense.
    # This must not prevent an explicit empty transport-Overlord mission.
    if unit.type_id != UnitTypeId.OVERLORDTRANSPORT:
        blocked.append(UnitTask.Reserved)
    return not any(roles.is_in_role(role, unit) for role in blocked)


def style_move_type_name(style: str) -> str:
    return {
        "attack": "Assault",
        "clear": "Assault",
        # This Sharpy version has no MoveType.Hold. MissionMicroRules supplies
        # equivalent hold behavior after Assault micro proposes each command.
        "defend": "Assault",
    }.get(style, "Assault")


def transport_drop_point(zone_center, own_start, *, standoff: float = TRANSPORT_STANDOFF):
    """Point on the line from enemy zone toward our start (do not dive the base)."""
    if zone_center.distance_to(own_start) <= 1e-3:
        return zone_center
    # Point2.towards does not clamp: a short zone-to-home distance must not
    # produce a hold point behind our home (or negative standoff dive forward).
    distance = zone_center.distance_to(own_start)
    return zone_center.towards(own_start, min(distance, max(0.0, standoff)))


def defend_leash_radius(zone_radius: float, leash_factor: float = PROVISIONAL_DEFEND_LEASH) -> float:
    return max(8.0, float(zone_radius) * leash_factor)


def march_speed(unit) -> float:
    """Movement speed used only to tell the slow body from faster units."""
    raw = getattr(unit, "movement_speed", None)
    try:
        speed = float(raw)
    except (TypeError, ValueError):
        return 1.0
    if speed != speed or speed <= 0.1:
        return 0.5
    return speed


def _march_weight(unit) -> float:
    """Alive supply, not the extra supply charged when training a morph.

    Unit type data comes from the current game, without needing a controller.
    Unknown and zero-supply units retain a one-body fallback.
    """
    data = getattr(unit, "_type_data", None)
    raw = getattr(getattr(data, "_proto", None), "food_required", None)
    try:
        weight = float(raw)
    except (TypeError, ValueError):
        return 1.0
    return weight if isfinite(weight) and weight > 0 else 1.0


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    return ordered[(len(ordered) - 1) // 2]


def _center(units) -> "Point2":
    from sc2.position import Point2

    count = len(units)
    return Point2((
        sum(float(unit.position.x) for unit in units) / count,
        sum(float(unit.position.y) for unit in units) / count,
    ))


def march_pacers(units, target, now, history):
    """Let a small stalled tail catch up without setting the pace of the march.

    Measure actual displacement so a moving column rounding a corner still
    counts as progressing. All members continue receiving mission orders.
    """
    members = [u for u in units if not getattr(u, "is_structure", False)]
    if len(members) < 2:
        history.clear()
        return members
    distances = {u.tag: u.distance_to(target) for u in members}
    middle = _median(list(distances.values()))
    stalled = set()
    for tag in history.keys() - distances.keys():
        del history[tag]
    for unit in members:
        tag = unit.tag
        origin, since = history.get(tag, (unit.position, now))
        if now < since or unit.position.distance_to(origin) > MARCH_STALL_RADIUS:
            origin, since = unit.position, now
        history[tag] = origin, since
        if now - since >= MARCH_STALL_SECONDS and distances[tag] > middle + MARCH_STALL_RADIUS:
            stalled.add(tag)
    if not stalled:
        return members
    weight = sum(_march_weight(u) for u in members)
    if sum(_march_weight(u) for u in members if u.tag in stalled) >= weight * MARCH_SLOW_SHARE_KEEP:
        return members
    return [u for u in members if u.tag not in stalled]


def march_formation(units, target):
    """Units that have run too far ahead of an attack march, and where to wait.

    The anchor is the slower part of the army. Rear cohorts count by supply,
    so heavy units are not mistaken for a few stragglers among many Marines.
    Small distant tails are ignored. Returns (ahead, hold_point, rear_units).
    """
    members = [unit for unit in units if not getattr(unit, "is_structure", False)]
    if len(members) < 2:
        return [], None, []

    weights = {unit.tag: _march_weight(unit) for unit in members}
    significant_weight = sum(weights.values()) * MARCH_SLOW_SHARE_KEEP
    speeds = [march_speed(unit) for unit in members]
    slowest = min(speeds)
    slow_tags = {
        unit.tag for unit, speed in zip(members, speeds)
        if speed <= slowest * MARCH_SLOW_SPEED_RATIO
    }
    slow = [unit for unit in members if unit.tag in slow_tags]
    faster = [unit for unit in members if unit.tag not in slow_tags]
    if faster and sum(weights[unit.tag] for unit in slow) < significant_weight:
        slow_distance = _median([unit.distance_to(target) for unit in slow])
        fast_distance = _median([unit.distance_to(target) for unit in faster])
        if slow_distance > fast_distance + MARCH_STRAGGLER_GAP:
            slow = []

    anchor = slow or members
    distances = [unit.distance_to(target) for unit in anchor]
    median = _median(distances)
    # A count median may put the entire Tank body outside the cutoff. Move
    # the anchor back to any substantial rear cohort before trimming. Repeat
    # so a lone unit even farther behind that cohort still cannot pin it.
    while True:
        distant = [unit for unit, distance in zip(anchor, distances)
                   if distance > median + MARCH_STRAGGLER_GAP]
        if not distant or sum(weights[unit.tag] for unit in distant) < significant_weight:
            break
        median = _median([unit.distance_to(target) for unit in distant])
    kept = [unit for unit, distance in zip(anchor, distances) if distance <= median + MARCH_STRAGGLER_GAP]
    rear_distance = max(unit.distance_to(target) for unit in kept)
    if rear_distance <= MARCH_MAX_AHEAD:
        return [], None, kept
    rear_units = [unit for unit in kept if unit.distance_to(target) >= rear_distance - 1.5]
    if not rear_units:
        rear_units = kept
    rear_tags = {unit.tag for unit in rear_units}
    ahead = [
        unit for unit in members
        if unit.tag not in rear_tags
        and unit.distance_to(target) < rear_distance - MARCH_MAX_AHEAD
    ]
    if not ahead:
        return [], None, rear_units

    center = _center(rear_units)
    gap = center.distance_to(target)
    if gap <= 1.0:
        return [], None, rear_units
    hold = center.towards(target, min(MARCH_MAX_AHEAD * 0.5, gap - 0.5))
    return ahead, hold, rear_units
