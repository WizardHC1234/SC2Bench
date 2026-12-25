"""Observable army activity, independent of tactical decisions."""

from collections import Counter
from statistics import median

GROUP_ENEMY_OBSERVATION_RADIUS = 15.0
REGROUP_RADIUS = 10.0


def member_zones(members, registry):
    """Use the current zone inventory, falling back only for unmapped tags."""
    if not registry or not members:
        return {}
    centers = [(key, registry.center_for(key)) for key in registry.zone_ids]
    centers = [(key, xy) for key, xy in centers if xy is not None]
    if not centers:
        return {}
    counts = Counter()
    positions = getattr(registry, "own_zones", {})
    for unit in members:
        zone = positions.get(getattr(unit, "tag", None))
        if zone is not None:
            counts[zone] += 1
            continue
        x, y = unit.position
        zone, _ = min(centers, key=lambda item: (item[1][0]-x)**2 + (item[1][1]-y)**2)
        counts[zone] += 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


def battlecruiser_recovery(members, ai):
    """Disjoint current states. A home position alone is not evidence of a jump."""
    from sc2.ids.ability_id import AbilityId as A
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env.backends.sharpy.terran_micro import MicroBattlecruiserSafe

    ships = {u.tag: u for u in members if u.type_id == U.BATTLECRUISER}
    if not ships:
        return {}
    repairing = set()
    repairs = {A.EFFECT_REPAIR, A.EFFECT_REPAIR_SCV, A.EFFECT_REPAIR_MULE}
    for worker in ai.units:
        if worker.type_id not in {U.SCV, U.MULE} or not worker.orders:
            continue
        order = worker.orders[0]
        if (order.ability.id in repairs or getattr(order.ability, "exact_id", None) in repairs):
            ship = ships.get(order.target) if isinstance(order.target, int) else None
            if ship is not None and worker.distance_to(ship.position) < 4:
                repairing.add(ship.tag)
    counts = Counter()
    for ship in ships.values():
        if ship.orders and ship.orders[0].ability.id == A.EFFECT_TACTICALJUMP:
            counts["jumping"] += 1
        elif ship.tag in repairing:
            counts["repair_target"] += 1
        elif ship.health_percentage < MicroBattlecruiserSafe.CRITICAL_HP:
            counts["critical"] += 1
    if counts["critical"] and MicroBattlecruiserSafe.no_repair_crew(ai):
        counts["critical_no_crew"] = counts.pop("critical")
    return dict(counts)


def update_regrouping(joining, members, cargo_tags, unit_name, *, defending_tags=()):
    """Track first contact with the active mission's core, including cargo."""
    if not joining:
        return {}
    defending = set(defending_tags)
    positions = {u.tag: (u, u.position) for u in members}
    for u in members:
        for passenger in getattr(u, "passengers", ()) or ():
            if passenger.tag in cargo_tags:
                positions[passenger.tag] = (passenger, u.position)
                if u.tag in defending:
                    defending.add(passenger.tag)
    # A borrowed unit remains a member, but cannot meet or anchor the column.
    joining.intersection_update(positions)
    incoming = joining - defending
    if not incoming:
        return {}
    core = [p for tag, (_, p) in positions.items() if tag not in joining and tag not in defending]
    if not core:
        joining.difference_update(incoming)  # Active survivors form the new core.
        return {}
    # Anchor on an actual member near the median so a straggler cannot
    # acknowledge arrival for an entire column moving behind the group.
    x, y = median(p.x for p in core), median(p.y for p in core)
    anchor = min(core, key=lambda p: (p.x-x)**2 + (p.y-y)**2)
    # A wide formation can meet reinforcements along its edge.
    nearby = [p for p in core if p.distance_to(anchor) <= REGROUP_RADIUS]
    counts = Counter()
    for tag in incoming:
        unit, position = positions[tag]
        if any(position.distance_to(p) <= REGROUP_RADIUS for p in nearby):
            joining.remove(tag)
        else:
            name = unit_name(unit.type_id)
            if name:
                counts[name] += 1
    return dict(sorted(counts.items()))


def observe_group_activity(members, enemy_units, enemy_structures, *, unit_values=None):
    """Count visible enemies near any on-map member, never fog memory.

    Weapon cooldown is evidence of recent weapon use, not a judgement that
    combat is ongoing. Loaded passengers have no on-map position and are not
    included; their carrier is included when it belongs to this group.
    """
    members = list(members)
    if not members:
        return {"visible_enemy_nearby": None, "weapon_cooldown_active_count": None}

    from sc2bench_env.backends.sharpy.micro import native_command_locked
    from sc2bench_env.backends.sharpy.weapon_facts import has_active_weapon, observed_weapon_reaches

    in_range = False

    def count_nearby(enemies):
        nonlocal in_range
        tags = set()
        for enemy in enemies:
            if (not bool(getattr(enemy, "is_visible", False))
                    or any(bool(getattr(enemy, flag, False)) for flag in
                           ("is_snapshot", "is_memory", "is_hallucination"))):
                continue
            for member in members:
                distance = member.distance_to(enemy.position)
                if distance > GROUP_ENEMY_OBSERVATION_RADIUS:
                    continue
                tags.add(enemy.tag)
                if in_range or unit_values is None or not getattr(enemy, "can_be_attacked", True):
                    break
                if (has_active_weapon(member)
                        and observed_weapon_reaches(member, enemy, unit_values, distance=distance)
                        and not native_command_locked(member)):
                    in_range = True
                    break
        return len(tags)

    cooldowns = [getattr(member, "weapon_cooldown", None) for member in members]
    result = {
        "visible_enemy_nearby": {
            "units": count_nearby(enemy_units),
            "buildings": count_nearby(enemy_structures),
        },
        "weapon_cooldown_active_count": (
            sum(value > 0 for value in cooldowns)
            if all(value is not None for value in cooldowns) else None
        ),
    }
    if in_range:
        result["target_in_range"] = True
    hurt = sum(getattr(member, "shield_health_percentage", 1) < 0.5 for member in members)
    if hurt:
        result["below_half_health"] = hurt
    return result
