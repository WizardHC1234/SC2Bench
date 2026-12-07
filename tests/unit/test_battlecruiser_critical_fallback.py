"""Critical repair unlock through the real Safe -> upstream -> Generic path."""
from types import SimpleNamespace as NS

import pytest

from sc2.ids.ability_id import AbilityId as A
from sc2.position import Point2
from sharpy.combat import MoveType, NoAction
from tests.unit.test_battlecruiser_repair_wait import order, scene, solve


def critical_scene(*, worker_orders=(), jump_ready=False):
    micro, bc, worker, command = scene(worker_orders=worker_orders, jump_ready=jump_ready)
    home = Point2((-8, -6))
    waypoint = Point2((8, 8))
    micro.zone_manager = NS(our_zones_with_minerals=[NS(behind_mineral_position_center=home)])
    calls = []

    def air_path(start, target):
        calls.append((start, target))
        return waypoint

    micro.pather = NS(find_influence_air_path=air_path)
    return micro, bc, worker, command, home, waypoint, calls


@pytest.mark.parametrize("health", [4, 20, 100])
@pytest.mark.parametrize("worker_orders", [[], [order(A.HARVEST_GATHER_SCV, 20)],
                                          [order(A.EFFECT_REPAIR, 99)]])
def test_critical_ready_bc_without_real_repair_takes_home_air_path(health, worker_orders):
    micro, bc, _, command, home, waypoint, calls = critical_scene(worker_orders=worker_orders)
    result = solve(micro, bc, command, health=health)
    assert bc.weapon_cooldown == 0
    assert not result.is_attack and result.ability is None
    assert result.position == waypoint and result.position != command.position
    assert calls == [(bc.position, home)]
    assert command.is_attack and micro.move_type == MoveType.Assault


@pytest.mark.parametrize("missing", ["empty", "no_zones_attribute", "no_zone_manager", "no_mineral_point"])
def test_critical_fallback_uses_start_location_without_a_home_mineral_zone(missing):
    micro, bc, _, command, _, waypoint, calls = critical_scene()
    if missing == "empty":
        micro.zone_manager.our_zones_with_minerals = []
    elif missing == "no_zones_attribute":
        micro.zone_manager = NS()
    elif missing == "no_zone_manager":
        micro.zone_manager = None
    else:
        micro.zone_manager.our_zones_with_minerals = [NS()]
    result = solve(micro, bc, command, health=20)
    assert not result.is_attack and result.position == waypoint
    assert calls == [(bc.position, micro.ai.start_location)]


@pytest.mark.parametrize("health", [4, 20, 100])
def test_critical_bc_stays_with_a_real_repair_while_hp_improves(health):
    micro, bc, _, command, _, _, calls = critical_scene(worker_orders=[order(A.EFFECT_REPAIR_SCV, 1)])
    first = solve(micro, bc, command, health=health)
    assert not first.is_attack and first.position == bc.position
    for loop, recovered in [(10, health + 1), (20, health + 2), (30, health + 3)]:
        result = solve(micro, bc, command, loop=loop, health=recovered)
        assert not result.is_attack and result.position == bc.position
    assert not calls


def test_critical_bc_with_stalled_repair_goes_home_after_existing_grace():
    micro, bc, _, command, home, waypoint, calls = critical_scene(worker_orders=[order(A.EFFECT_REPAIR_SCV, 1)])
    assert solve(micro, bc, command, health=20).position == bc.position
    assert solve(micro, bc, command, loop=20).position == bc.position
    result = solve(micro, bc, command, loop=30)
    assert not result.is_attack and result.position == waypoint
    assert calls == [(bc.position, home)]


@pytest.mark.parametrize("health", [165, 200, 400])
def test_threshold_and_healthier_bcs_keep_the_real_upstream_attack(health):
    micro, bc, _, command, _, _, calls = critical_scene()
    result = solve(micro, bc, command, health=health)
    assert result.is_attack and result.position == command.position and result.ability is None
    assert not calls


def test_critical_bc_keeps_available_jump_before_fallback():
    micro, bc, _, command, _, _, calls = critical_scene(jump_ready=True)
    result = solve(micro, bc, command, health=4)
    assert result.ability == A.EFFECT_TACTICALJUMP
    assert result.position == micro.ai.start_location and not calls


@pytest.mark.parametrize("ability", [A.EFFECT_TACTICALJUMP, A.YAMATO_YAMATOGUN])
def test_critical_fallback_does_not_interrupt_a_native_spell_channel(ability):
    micro, bc, _, command, _, _, calls = critical_scene()
    bc.orders = [order(ability, Point2((0, 0)))]
    assert isinstance(solve(micro, bc, command, health=4), NoAction)
    assert not calls


@pytest.mark.parametrize("retreat", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_critical_bc_keeps_the_explicit_retreat_destination(retreat):
    micro, bc, _, command, _, _, calls = critical_scene()
    micro.move_type = retreat
    result = solve(micro, bc, command, health=4)
    assert not result.is_attack and result.position == command.position
    assert not calls
