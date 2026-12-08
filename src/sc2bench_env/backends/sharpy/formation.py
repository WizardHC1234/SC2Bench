"""Army role facts and local forward geometry, independent of the controller.

Depth is measured backward along the mission axis: negative is ahead.
These helpers neither choose a mission nor replace spells, shooting or retreat.
The caller checks current weapon opportunities, threats and pathability.
"""
from collections import Counter
import math
import statistics


MAX_LOCAL_ADJUSTMENT = 3.0
MAX_CENTER_DISTANCE = 10.0
MIN_FORWARD_STEP = .5
MIN_SCREEN_HEALTH = .5
ANCHOR_FORWARD = 3.0
COOLDOWN_STEP = 1.0
MARINE_FRONT_OFFSET = .75
DEPTHS = {"screen": -1.25, "main": 0.0, "fire_support": 2.0,
          "protected_support": 2.5}

# canonical identity, role, depth, physical domain, physically movable.
# Explicit native forms avoid assigning an unrecognized unit to the main rank.
TERRAN_FORMS = {
    "MARINE": ("marine", "main", 0.0, "ground", True),
    "MARAUDER": ("marauder", "screen", -1.25, "ground", True),
    "REAPER": ("reaper", "mobile_specialist", None, "ground", True),
    "GHOST": ("ghost", "protected_support", 2.5, "ground", True),
    "HELLION": ("hellion", "mobile_specialist", None, "ground", True),
    "HELLIONTANK": ("hellbat", "screen", -1.25, "ground", True),
    "WIDOWMINE": ("widow_mine", "deployed_specialist", None, "ground", True),
    "WIDOWMINEBURROWED": ("widow_mine", "deployed_specialist", None, "ground", False),
    "CYCLONE": ("cyclone", "mobile_specialist", None, "ground", True),
    "SIEGETANK": ("siege_tank", "fire_support", 2.0, "ground", True),
    "SIEGETANKSIEGED": ("siege_tank", "fire_support", 2.0, "ground", False),
    "THOR": ("thor", "main", .5, "ground", True),
    "THORAP": ("thor", "main", .5, "ground", True),
    "VIKINGFIGHTER": ("viking", "air_combat", None, "air", True),
    "VIKINGASSAULT": ("viking", "main", 0.0, "ground", True),
    "MEDIVAC": ("medivac", "air_support", None, "air", True),
    "LIBERATOR": ("liberator", "air_combat", None, "air", True),
    "LIBERATORAG": ("liberator", "deployed_specialist", None, "air", False),
    "RAVEN": ("raven", "air_support", None, "air", True),
    "BANSHEE": ("banshee", "air_combat", None, "air", True),
    "BATTLECRUISER": ("battlecruiser", "air_combat", None, "air", True),
}

# These are approach preferences, not universal matchup counters. The depths
# reuse the existing local pacing scale; they are not distances from a guide.
# Roaches screen the more fragile ranged damage dealers. Banelings, Lurkers
# and Swarm Hosts retain their specialized contact/deployment controllers.
# https://swarmscblog.wordpress.com/2017/11/21/unit-spotlight-hydralisk/
ZERG_FORMS = {
    "ZERGLING": ("zergling", "screen", -1.25, "ground", True),
    "ULTRALISK": ("ultralisk", "screen", -1.25, "ground", True),
    "ROACH": ("roach", "main", 0.0, "ground", True),
    "HYDRALISK": ("hydralisk", "fire_support", 2.0, "ground", True),
    "RAVAGER": ("ravager", "fire_support", 2.0, "ground", True),
    "QUEEN": ("queen", "protected_support", 2.5, "ground", True),
    "INFESTOR": ("infestor", "protected_support", 2.5, "ground", True),
    "BANELING": ("baneling", "mobile_specialist", None, "ground", True),
    "LURKERMP": ("lurker", "deployed_specialist", None, "ground", True),
    "SWARMHOSTMP": ("swarm_host", "deployed_specialist", None, "ground", True),
    "MUTALISK": ("mutalisk", "air_combat", None, "air", True),
    "CORRUPTOR": ("corruptor", "air_combat", None, "air", True),
    "BROODLORD": ("brood_lord", "air_combat", None, "air", True),
    "VIPER": ("viper", "air_support", None, "air", True),
    "OVERLORD": ("overlord", "air_support", None, "air", True),
    "OVERLORDTRANSPORT": ("transport_overlord", "air_support", None, "air", True),
    "OVERSEER": ("overseer", "air_support", None, "air", True),
    "OVERSEERSIEGEMODE": ("overseer", "air_support", None, "air", False),
}
# Burrowed forms never enter ordinary formation slots. In particular, a
# tunneling upgrade may make a burrowed Roach mobile; that is not an invitation
# to move it to an exposed surface-army slot. Infestors can move while burrowed.
for _surface, _burrowed in (
    ("ZERGLING", "ZERGLINGBURROWED"), ("ULTRALISK", "ULTRALISKBURROWED"),
    ("ROACH", "ROACHBURROWED"), ("HYDRALISK", "HYDRALISKBURROWED"),
    ("RAVAGER", "RAVAGERBURROWED"), ("QUEEN", "QUEENBURROWED"),
    ("INFESTOR", "INFESTORBURROWED"), ("BANELING", "BANELINGBURROWED"),
    ("LURKERMP", "LURKERMPBURROWED"), ("SWARMHOSTMP", "SWARMHOSTBURROWEDMP"),
):
    ZERG_FORMS[_burrowed] = (
        ZERG_FORMS[_surface][0], "deployed_specialist", None, "ground",
        _surface == "INFESTOR",
    )
del _surface, _burrowed

# Zealots engage first, short-ranged Archons behind them, then ranged damage
# and protected casters. Archon survival is mostly shields, not its 10 HP.
# https://liquipedia.net/starcraft2/Archon_(Legacy_of_the_Void)
PROTOSS_FORMS = {
    "ZEALOT": ("zealot", "screen", -1.25, "ground", True),
    "ARCHON": ("archon", "screen", -.5, "ground", True),
    "ADEPT": ("adept", "main", -.25, "ground", True),
    "STALKER": ("stalker", "main", 0.0, "ground", True),
    "IMMORTAL": ("immortal", "main", 0.0, "ground", True),
    "COLOSSUS": ("colossus", "fire_support", 2.0, "ground", True),
    "HIGHTEMPLAR": ("high_templar", "protected_support", 2.5, "ground", True),
    "SENTRY": ("sentry", "protected_support", 2.5, "ground", True),
    "DISRUPTOR": ("disruptor", "protected_support", 2.5, "ground", True),
    "DARKTEMPLAR": ("dark_templar", "mobile_specialist", None, "ground", True),
    "PHOENIX": ("phoenix", "air_combat", None, "air", True),
    "ORACLE": ("oracle", "air_combat", None, "air", True),
    "VOIDRAY": ("void_ray", "air_combat", None, "air", True),
    "TEMPEST": ("tempest", "air_combat", None, "air", True),
    "CARRIER": ("carrier", "air_combat", None, "air", True),
    "MOTHERSHIP": ("mothership", "air_support", None, "air", True),
    "WARPPRISM": ("warp_prism", "air_support", None, "air", True),
    "WARPPRISMPHASING": ("warp_prism", "air_support", None, "air", False),
    "OBSERVER": ("observer", "air_support", None, "air", True),
    "OBSERVERSIEGEMODE": ("observer", "air_support", None, "air", False),
}
ARMY_FORMS = {**TERRAN_FORMS, **ZERG_FORMS, **PROTOSS_FORMS}
_ALIASES = {
    "HELLBAT": "HELLIONTANK", "VIKING": "VIKINGFIGHTER",
    "LURKER": "LURKERMP", "SWARMHOST": "SWARMHOSTMP",
    "TRANSPORTOVERLORD": "OVERLORDTRANSPORT",
}
_NON_ARMY = {
    "SCV", "MULE", "DRONE", "DRONEBURROWED", "PROBE", "LARVA", "EGG",
    "BANELINGCOCOON", "RAVAGERCOCOON", "LURKERMPEGG", "BROODLORDCOCOON",
    "OVERLORDCOCOON", "TRANSPORTOVERLORDCOCOON", "ADEPTPHASESHIFT",
    "DISRUPTORPHASED", "INTERCEPTOR", "LOCUSTMP", "LOCUSTMPFLYING", "BROODLING",
    "CHANGELING", "CHANGELINGZEALOT", "CHANGELINGMARINE", "CHANGELINGMARINESHIELD",
    "CHANGELINGZERGLING", "CHANGELINGZERGLINGWINGS",
}


def normalized(value):
    """Accept a native enum or an ordinary canonical/native name."""
    return "".join(c for c in str(getattr(value, "name", value)).upper() if c.isalnum())


def role_depth(unit, *, threat_bonus=()):
    """Classify current unit facts; bonus overlap is descriptive, not a score.

    ``unit`` supplies type, hp/hp_max, is_flying and is_structure. Shields,
    when present, contribute to the screen unit's remaining durability. Optional
    attributes and ground_range remain informational. Missing screen health
    does not qualify a unit for the front rank. Thor's lateral preference is
    metadata; the forward-only geometry does not enforce a side position.
    """
    kind = normalized(unit["type"])
    kind = _ALIASES.get(kind, kind)
    attrs = {normalized(a) for a in unit.get("attributes", ())}
    overlap = sorted(attrs & {normalized(a) for a in threat_bonus})
    hp, hp_max = unit.get("hp"), unit.get("hp_max", 0)
    shield, shield_max = unit.get("shield", 0), unit.get("shield_max", 0) or 0
    health = ((hp + (shield or 0)) / (hp_max + shield_max)
              if hp is not None and hp_max and hp_max > 0
              and (not shield_max or shield is not None) else None)
    result = dict(canonical=None, type=kind, role="excluded", depth=None,
                  domain="excluded", movable=False, slot_eligible=False,
                  health_fraction=health, threat_bonus_overlap=overlap,
                  risk_flags=[], lateral_preference="retain",
                  ground_range=unit.get("ground_range"))
    if overlap:
        result["risk_flags"].append("known_enemy_bonus_overlap")
    if unit.get("is_structure", False) or kind in _NON_ARMY or (hp is not None and hp <= 0):
        return result
    spec = ARMY_FORMS.get(kind)
    if spec is None:
        result["risk_flags"].append("unknown_type")
        return result
    canonical, role, depth, domain, movable = spec
    result.update(canonical=canonical, role=role, depth=depth, domain=domain, movable=movable)
    if unit.get("is_flying", False) and domain != "air":
        # An inconsistent/current airborne observation never enters ground slots.
        result.update(domain="air", depth=None)
        result["risk_flags"].append("airborne_ground_form")
    if role == "screen" and result["domain"] == "ground":
        if health is None or health < MIN_SCREEN_HEALTH:
            result.update(role="main", depth=.75)
            result["risk_flags"].append("unknown_screen_health" if health is None else "injured_screen")
    if kind in {"THOR", "THORAP"}:
        result["lateral_preference"] = "outer"
        result["risk_flags"].append("bulky_body_keep_passage")
    result["slot_eligible"] = (result["domain"] == "ground" and movable
                               and result["depth"] is not None)
    return result


def role_summary(units):
    """Report available relative ranks, keeping MM cooldown eligibility separate.

    Missing roles are skipped. Pure compositions, equal-depth ranks, support-only
    armies and specialists retain the original controller. Native forms of one
    canonical identity do not count as two different unit types.
    """
    plans = [role_depth(unit) for unit in units]
    eligible = [plan for plan in plans if plan["slot_eligible"]]
    identities = {plan["canonical"] for plan in eligible}
    ranks = {(plan["role"], plan["depth"]) for plan in eligible}
    if not eligible:
        reason = "no_eligible_ground_units"
    elif not any(plan["role"] in {"screen", "main"} for plan in eligible):
        reason = "support_only"
    elif len(identities) < 2:
        reason = "single_unit_type"
    elif len(ranks) < 2:
        reason = "no_relative_depth"
    else:
        reason = None
    marine = any(plan["canonical"] == "marine" for plan in eligible)
    healthy_ma = any(plan["canonical"] == "marauder" and plan["role"] == "screen"
                     for plan in eligible)
    mm_reason = None if marine and healthy_ma else (
        "missing_marine" if not marine else "missing_healthy_marauder")
    return dict(roles=dict(Counter(plan["role"] for plan in plans)),
                ground_available=reason is None, fallback_reason=reason,
                mm_available=mm_reason is None, mm_fallback_reason=mm_reason)


def approach_waypoint(position, center, goal, depth, *, route_point=None):
    """Issue a bounded route step, using the group axis only to pace ranks.

    The caller supplies the army center and the original ground-route point.
    That point takes precedence over the mission goal: a locally reachable
    shortcut toward the enemy can lead into the wrong side of a cliff. Route
    steps converge on the original waypoint rather than preserving a parallel
    lateral offset outside the exit. Without a supplied route point, the pure
    geometry keeps its lateral offset. Units beyond their slot or route point
    keep the original command; a relative rank never pulls them backward.
    """
    if depth is None or math.dist(position, center) > MAX_CENTER_DISTANCE:
        return None
    if route_point is not None:
        goal = route_point
    length = math.dist(center, goal)
    if length <= 0:
        return None
    axis = tuple((goal[i] - center[i]) / length for i in (0, 1))
    progress = sum((position[i] - center[i]) * axis[i] for i in (0, 1))
    ideal_progress = min(length, ANCHOR_FORWARD - depth)
    forward = ideal_progress - progress
    if forward < MIN_FORWARD_STEP:
        return None
    step = min(MAX_LOCAL_ADJUSTMENT, forward)
    direction = axis
    if route_point is not None:
        route_distance = math.dist(position, route_point)
        if route_distance <= 0:
            return None
        direction = tuple((route_point[i] - position[i]) / route_distance for i in (0, 1))
        step = min(step, route_distance)
    return dict(point=tuple(position[i] + direction[i] * step for i in (0, 1)),
                axis=axis, forward_step=step, ideal_progress=ideal_progress)


def cooldown_waypoint(position, center, goal, marine_positions):
    """The MM candidate geometry: nearby Marine median plus .75, at most 1 tile.

    Real readiness, health, enemy composition and original-action guards belong
    to the controller; this function does not decide whether to replace a MOVE.
    """
    length = math.dist(center, goal)
    if length <= 0 or math.dist(position, center) > MAX_CENTER_DISTANCE:
        return None
    axis = tuple((goal[i] - center[i]) / length for i in (0, 1))
    nearby = [point for point in marine_positions if math.dist(position, point) <= MAX_CENTER_DISTANCE]
    if not nearby:
        return None
    def progress(point):
        return sum((point[i] - center[i]) * axis[i] for i in (0, 1))
    median = statistics.median(progress(point) for point in nearby)
    own = progress(position)
    forward = min(length, median + MARINE_FRONT_OFFSET) - own
    if forward < MIN_FORWARD_STEP:
        return None
    step = min(COOLDOWN_STEP, forward)
    return dict(point=tuple(position[i] + axis[i] * step for i in (0, 1)),
                axis=axis, forward_step=step, own_progress=own,
                marine_median_progress=median)


def may_adjust_approach(plan, *, move_type, has_firing_opportunity,
                        distance_to_slot, ability_active=False, retreating=False,
                        dodging=False, transform_pending=False):
    """Keep action precedence explicit; True permits only a local correction."""
    return (plan["slot_eligible"] and plan["domain"] == "ground"
            and plan["movable"] and plan["depth"] is not None
            and move_type == "Assault" and not has_firing_opportunity
            and not any((ability_active, retreating, dodging, transform_pending))
            and 0 < distance_to_slot <= MAX_LOCAL_ADJUSTMENT)
