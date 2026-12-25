"""Shared active-weapon facts for observation and mission power estimates."""


def observed_weapon_reaches(attacker, target, unit_values, *, distance=None) -> bool:
    """Check the normal weapon match first, then apply current range limits."""
    if unit_values is None:
        if not attacker.target_in_range(target):
            return False
    else:
        reach = unit_values.real_range(attacker, target)
        if reach <= 0:
            return False
        if distance is None:
            distance = attacker.distance_to(target)
        if distance > reach:
            return False

    # Blinding Cloud reduces weapon reach to contact. The effect can linger
    # briefly on a unit after it leaves the visible cloud.
    if any(buff.name == "BLINDINGCLOUD" for buff in getattr(attacker, "buffs", ())):
        if distance is None:
            distance = attacker.distance_to(target)
        return distance <= attacker.radius + target.radius
    return True


def has_active_weapon(unit) -> bool:
    """Spell reach is not weapon capability; special automatic attacks remain.

    This is not a full tactical threat model: spell damage, hidden enemies and
    weapon cooldowns are left to Sharpy micro, not inferred as visible firepower.
    """
    name = getattr(getattr(unit, "type_id", None), "name", "")
    return (
        bool(getattr(unit, "is_ready", True))
        and float(getattr(unit, "health", 1)) > 0
        and (bool(getattr(unit, "can_attack", False))
             or name in {"CARRIER", "WIDOWMINEBURROWED"})
        and (name != "PHOTONCANNON" or bool(getattr(unit, "is_powered", False)))
    )
