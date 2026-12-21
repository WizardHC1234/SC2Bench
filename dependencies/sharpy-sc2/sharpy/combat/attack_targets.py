"""Checks shared by focus fire and final unit-target attack submission."""
from sc2.ids.unit_typeid import UnitTypeId


def invalid_target(ai, target):
    return (
        getattr(target, "tag", None) in getattr(getattr(ai, "state", None), "dead_units", ())
        or (getattr(target, "type_id", None) == UnitTypeId.LOCUSTMP
            and target.tag in getattr(ai, "_bench_spawning_locusts", ()))
        or getattr(target, "is_memory", False)
        or getattr(target, "is_snapshot", False)
        or not getattr(target, "is_visible", True)
        or not getattr(target, "can_be_attacked", True)
    )


def tag_on_cooldown(ai, unit, target):
    blocked = getattr(ai, "_bench_unit_attack_rejections", None)
    return bool(blocked) and blocked.get((unit.type_id.value, target.tag), 0) > ai.time


def ground_target_blocked(ai, target):
    if getattr(target, "is_flying", False) or target.type_id == UnitTypeId.VIKINGFIGHTER:
        return True
    # On first contact the landing animation can still be in progress. Wait
    # one observation for a ground form, even if the approach was in fog.
    if target.type_id in (UnitTypeId.VIKINGASSAULT, UnitTypeId.LOCUSTMP):
        previous = getattr(ai, "_enemy_units_previous_map", None)
        if previous is not None:
            prior = previous.get(target.tag)
            if prior is None or not prior.is_visible or prior.type_id != target.type_id:
                return True
            if target.type_id == UnitTypeId.VIKINGASSAULT:
                # A Viking first seen mid-landing already reports the ground form.
                # Distinguish vertical descent from walking down a ramp.
                before = getattr(prior, "position3d", None)
                current = getattr(target, "position3d", None)
                if (before is not None and current is not None and before.z - current.z > 0.125
                        and prior.position.distance_to(target.position) < 0.25):
                    return True
    blocked = getattr(ai, "_bench_ground_attack_rejections", None)
    return bool(blocked) and blocked.get(getattr(target, "tag", None), 0) > ai.time
