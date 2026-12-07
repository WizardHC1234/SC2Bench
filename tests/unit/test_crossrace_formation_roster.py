"""Roster coverage and form safety for the shared approach preferences."""
import pytest

from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths

_ensure_runtime_paths()

from sc2.ids.unit_typeid import UnitTypeId as U
from sc2bench_env.backends.sharpy.formation import role_depth, role_summary
from sc2bench_env.backends.sharpy.races import protoss, zerg


def facts(kind, **changes):
    return dict(type=kind, hp=100, hp_max=100, **changes)


@pytest.mark.parametrize("adapter,worker", [(zerg, "drone"), (protoss, "probe")])
def test_every_supported_army_form_is_classified_without_a_default_front_rank(adapter, worker):
    # Derive coverage from the real train/morph catalog, not a copied test roster.
    names = (set(adapter.UNITS) - {worker}) | ({"archon"} if adapter is protoss else {"transport_overlord"})
    for name in names:
        forms = adapter.combat_unit_types(name)
        assert forms, name
        for form in forms:
            plan = role_depth(facts(form))
            assert "unknown_type" not in plan["risk_flags"], (name, form)
            assert plan["canonical"] is not None, (name, form)
            if "BURROWED" in form.name or plan["domain"] == "air":
                assert not plan["slot_eligible"], form


@pytest.mark.parametrize("kind", [U.BANELING, U.LURKERMP, U.SWARMHOSTMP,
                                  U.DARKTEMPLAR, U.ADEPTPHASESHIFT, U.DISRUPTORPHASED])
def test_special_contact_deployment_and_projectile_units_do_not_get_ordinary_ground_slots(kind):
    assert not role_depth(facts(kind))["slot_eligible"]


@pytest.mark.parametrize("shield,front", [(350, True), (170, True), (0, False)])
def test_archon_full_body_hp_does_not_hide_lost_shields(shield, front):
    plan = role_depth(dict(type=U.ARCHON, hp=10, hp_max=10, shield=shield, shield_max=350))
    assert plan["health_fraction"] == pytest.approx((10 + shield) / 360)
    assert (plan["role"] == "screen") is front


@pytest.mark.parametrize("kinds", [
    [U.ZERGLING, U.ROACH, U.HYDRALISK],
    [U.ROACH, U.RAVAGER],
    [U.ZEALOT, U.ARCHON, U.STALKER, U.COLOSSUS],
    [U.STALKER, U.COLOSSUS],
])
def test_available_relative_ranks_do_not_require_every_role_to_be_present(kinds):
    assert role_summary([facts(kind) for kind in kinds])["ground_available"]


@pytest.mark.parametrize("kinds", [
    [U.HYDRALISK, U.HYDRALISK],
    [U.INFESTOR, U.QUEEN],
    [U.HIGHTEMPLAR, U.SENTRY],
    [U.VIPER, U.MUTALISK],
    [U.CARRIER, U.OBSERVER],
])
def test_pure_support_or_air_compositions_keep_original_controllers(kinds):
    assert not role_summary([facts(kind) for kind in kinds])["ground_available"]
