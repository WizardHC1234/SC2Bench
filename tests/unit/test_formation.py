"""Role coverage and motion boundaries for optional Terran approach pacing."""
from types import SimpleNamespace

import pytest

from sc2bench_env.backends.sharpy.formation import (
    TERRAN_FORMS, approach_waypoint, cooldown_waypoint, may_adjust_approach,
    role_depth, role_summary,
)


def unit(kind, hp=100, hp_max=100, **extra):
    return dict(type=kind, hp=hp, hp_max=hp_max, **extra)


@pytest.mark.parametrize("kind,role,depth,domain,eligible", [
    ("MARINE", "main", 0, "ground", True),
    ("MARAUDER", "screen", -1.25, "ground", True),
    ("REAPER", "mobile_specialist", None, "ground", False),
    ("GHOST", "protected_support", 2.5, "ground", True),
    ("HELLION", "mobile_specialist", None, "ground", False),
    ("HELLIONTANK", "screen", -1.25, "ground", True),
    ("WIDOWMINE", "deployed_specialist", None, "ground", False),
    ("WIDOWMINEBURROWED", "deployed_specialist", None, "ground", False),
    ("CYCLONE", "mobile_specialist", None, "ground", False),
    ("SIEGETANK", "fire_support", 2, "ground", True),
    ("SIEGETANKSIEGED", "fire_support", 2, "ground", False),
    ("THOR", "main", .5, "ground", True),
    ("THORAP", "main", .5, "ground", True),
    ("VIKINGFIGHTER", "air_combat", None, "air", False),
    ("VIKINGASSAULT", "main", 0, "ground", True),
    ("MEDIVAC", "air_support", None, "air", False),
    ("LIBERATOR", "air_combat", None, "air", False),
    ("LIBERATORAG", "deployed_specialist", None, "air", False),
    ("RAVEN", "air_support", None, "air", False),
    ("BANSHEE", "air_combat", None, "air", False),
    ("BATTLECRUISER", "air_combat", None, "air", False),
])
def test_all_native_forms_have_explicit_role_and_mobility(kind, role, depth, domain, eligible):
    plan = role_depth(unit(kind))
    assert (plan["role"], plan["depth"], plan["domain"], plan["slot_eligible"]) == (
        role, depth, domain, eligible)
    if kind in {"SIEGETANKSIEGED", "WIDOWMINEBURROWED", "LIBERATORAG"}:
        assert plan["movable"] is False


def test_forms_cover_16_identities_and_accept_canonical_names_and_enums():
    assert len(TERRAN_FORMS) == 21
    assert len({spec[0] for spec in TERRAN_FORMS.values()}) == 16
    assert role_depth(unit("hellbat"))["type"] == "HELLIONTANK"
    assert role_depth(unit("siege_tank"))["role"] == "fire_support"
    assert role_depth(unit(SimpleNamespace(name="THORAP")))["lateral_preference"] == "outer"


@pytest.mark.parametrize("facts", [unit("SCV"), unit("MULE"), unit("UNKNOWN"),
    unit("MARINE", hp=0), unit("BARRACKS", is_structure=True)])
def test_non_army_dead_and_unknown_never_default_to_main(facts):
    plan = role_depth(facts)
    assert plan["role"] == "excluded" and not plan["slot_eligible"]


def test_current_health_controls_screen_without_hard_enemy_bonus_demotion():
    healthy = role_depth(unit("MARAUDER", hp=50, attributes=["Armored"]), threat_bonus=["armored"])
    assert healthy["role"] == "screen" and healthy["health_fraction"] == .5
    assert "known_enemy_bonus_overlap" in healthy["risk_flags"]
    injured = role_depth(unit("MARAUDER", hp=49))
    assert injured["role"] == "main" and injured["depth"] == .75
    unknown = role_depth(dict(type="HELLBAT"))
    assert unknown["role"] == "main" and "unknown_screen_health" in unknown["risk_flags"]
    assert not role_depth(unit("MARINE", is_flying=True))["slot_eligible"]


@pytest.mark.parametrize("types,available,reason", [
    (["MARINE", "SIEGETANK"], True, None),
    (["HELLBAT", "THOR"], True, None),
    (["MARAUDER", "MARINE"], True, None),
    (["MARINE", "MARINE"], False, "single_unit_type"),
    (["THOR", "THORAP"], False, "single_unit_type"),
    (["MARINE", "VIKINGASSAULT"], False, "no_relative_depth"),
    (["SIEGETANK", "GHOST"], False, "support_only"),
    (["CYCLONE", "MEDIVAC", "WIDOWMINE"], False, "no_eligible_ground_units"),
])
def test_missing_roles_do_not_require_a_screen_but_pure_or_support_armies_fall_back(types, available, reason):
    summary = role_summary([unit(kind) for kind in types])
    assert (summary["ground_available"], summary["fallback_reason"]) == (available, reason)


def test_mm_cooldown_eligibility_is_separate_from_general_ground_roles():
    assert not role_summary([unit("MARINE"), unit("SIEGETANK")])["mm_available"]
    assert role_summary([unit("MARINE"), unit("MARAUDER", hp=50)])["mm_available"]
    assert not role_summary([unit("MARINE"), unit("MARAUDER", hp=49)])["mm_available"]
    assert not role_summary([unit("MARINE"), unit("HELLBAT")])["mm_available"]


def test_approach_waypoint_keeps_lateral_caps_step_and_never_pulls_back():
    rear = approach_waypoint((2, -5), (0, 0), (0, 20), -1.25)
    assert rear["point"] == (2, -2) and rear["forward_step"] == 3
    assert approach_waypoint((2, 2), (0, 0), (0, 20), 0)["point"] == (2, 3)
    assert approach_waypoint((2, 4), (0, 0), (0, 20), 0) is None
    assert approach_waypoint((0, -11), (0, 0), (0, 20), 0) is None
    assert approach_waypoint((0, 0), (0, 0), (0, 0), 0) is None
    assert approach_waypoint((0, 0), (0, 0), (0, 20), None) is None
    assert approach_waypoint((0, 0), (0, 0), (20, 0), 2)["point"] == (1, 0)


def test_cooldown_waypoint_uses_local_median_and_never_holds_or_reverses():
    result = cooldown_waypoint((2, 0), (0, 0), (0, 20), [(0, 0), (0, 1), (0, 9), (0, 100)])
    assert result["point"] == (2, 1) and result["marine_median_progress"] == 1
    assert cooldown_waypoint((0, 2), (0, 0), (0, 20), [(0, 0)]) is None
    assert cooldown_waypoint((0, 0), (0, 0), (0, 20), [(0, 100)]) is None


@pytest.mark.parametrize("guard", [dict(has_firing_opportunity=True), dict(ability_active=True),
    dict(retreating=True), dict(dodging=True), dict(transform_pending=True),
    dict(move_type="DefensiveRetreat"), dict(distance_to_slot=0), dict(distance_to_slot=3.1)])
def test_motion_guards_retain_original_action(guard):
    args = dict(move_type="Assault", has_firing_opportunity=False, distance_to_slot=1)
    assert may_adjust_approach(role_depth(unit("MARINE")), **args)
    args.update(guard)
    assert not may_adjust_approach(role_depth(unit("MARINE")), **args)
    assert not may_adjust_approach(role_depth(unit("SIEGETANKSIEGED")),
                                   move_type="Assault", has_firing_opportunity=False, distance_to_slot=1)
