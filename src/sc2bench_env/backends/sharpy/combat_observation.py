"""Observable army activity, independent of tactical decisions."""

from collections import Counter
from statistics import median

GROUP_ENEMY_OBSERVATION_RADIUS = 15.0
REGROUP_RADIUS = 10.0


def member_zones(members, registry):
    """Count on-map members by nearest expansion, largest count first."""
    if not registry or not members:
        return {}
    centers = [(key, registry.center_for(key)) for key in registry.zone_ids]
    centers = [(key, xy) for key, xy in centers if xy is not None]
    if not centers:
        return {}
    counts = Counter()
    for unit in members:
        x, y = unit.position
        zone, _ = min(centers, key=lambda item: (item[1][0]-x)**2 + (item[1][1]-y)**2)
        counts[zone] += 1
    return dict(sorted(counts.items(), key=lambda item: (-item[1], item[0])))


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


def observe_group_activity(members, enemy_units, enemy_structures):
    """Count visible enemies near any on-map member, never fog memory.

    Weapon cooldown is evidence of recent weapon use, not a judgement that
    combat is ongoing. Loaded passengers have no on-map position and are not
    included; their carrier is included when it belongs to this group.
    """
    members = list(members)
    if not members:
        return {"visible_enemy_nearby": None, "weapon_cooldown_active_count": None}

    def count_nearby(enemies):
        tags = set()
        for enemy in enemies:
            if (not bool(getattr(enemy, "is_visible", False))
                    or any(bool(getattr(enemy, flag, False)) for flag in
                           ("is_snapshot", "is_memory", "is_hallucination"))):
                continue
            if any(member.distance_to(enemy.position) <= GROUP_ENEMY_OBSERVATION_RADIUS
                   for member in members):
                tags.add(enemy.tag)
        return len(tags)

    cooldowns = [getattr(member, "weapon_cooldown", None) for member in members]
    return {
        "visible_enemy_nearby": {
            "units": count_nearby(enemy_units),
            "buildings": count_nearby(enemy_structures),
        },
        "weapon_cooldown_active_count": (
            sum(value > 0 for value in cooldowns)
            if all(value is not None for value in cooldowns) else None
        ),
    }
