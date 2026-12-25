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


@pytest.mark.parametrize("crew", ["none", "working", "pending", "affordable", "mule"])
@pytest.mark.parametrize("jump_ready", [False, True])
def test_last_ships_resume_attack_only_when_a_repair_crew_is_unavailable(crew, jump_ready):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.units import Units

    micro, bc, worker, command, _, waypoint, _ = critical_scene(jump_ready=jump_ready)
    micro.ai.supply_workers = int(crew == "working")
    micro.ai.can_afford = lambda kind, check_supply_cost: crew == "affordable"
    micro.ai.already_pending = lambda kind: int(crew == "pending")
    if crew == "mule":
        worker.type_id = U.MULE
    if crew not in {"working", "mule"}:
        micro.ai.units = Units([bc], micro.ai)
    result = solve(micro, bc, command, health=40)
    if crew == "none":
        assert result.is_attack and result.position == command.position
        assert result.ability is None
        micro.move_type = MoveType.DefensiveRetreat
        result = solve(micro, bc, command, loop=10, health=40)
        assert not result.is_attack and result.position == command.position
        bc.orders = [order(A.EFFECT_TACTICALJUMP, Point2((0, 0)))]
        assert isinstance(solve(micro, bc, command, loop=20, health=40), NoAction)
    elif jump_ready:
        assert result.ability == A.EFFECT_TACTICALJUMP
    else:
        assert not result.is_attack and result.position == waypoint


def test_ready_jump_does_not_interrupt_local_repairs_or_freeze_an_idle_ship():
    micro, bc, worker, command, _, waypoint, _ = critical_scene(
        worker_orders=[order(A.EFFECT_REPAIR_SCV, 1)], jump_ready=True)
    worker.is_constructing_scv = False
    zone = NS(our_townhall=NS(is_ready=True), assaulting_enemies=[], mineral_line_center=Point2((11, 10)),
              our_units=micro.ai.units, our_workers=[worker])
    micro.zone_manager.our_zones = [zone]
    assert solve(micro, bc, command, health=100).position == bc.position
    assert solve(micro, bc, command, loop=10, health=105).position == bc.position
    assert solve(micro, bc, command, loop=40, health=105).position == waypoint
    worker.orders = []
    assert solve(micro, bc, command, loop=50, health=105).position == waypoint
    micro.move_type = MoveType.DefensiveRetreat
    assert solve(micro, bc, command, loop=60, health=105).position == command.position


@pytest.mark.parametrize("unavailable", ["unfinished", "unmanned", "building", "unsafe"])
def test_critical_ship_returns_to_staffed_base_even_if_minerals_run_low(unavailable):
    micro, bc, worker, command, _, waypoint, calls = critical_scene()
    worker.is_constructing_scv = False
    local = NS(our_townhall=NS(is_ready=True), our_workers=[worker], assaulting_enemies=[], our_units=micro.ai.units,
               mineral_line_center=Point2((12, 13)))
    other = NS(our_townhall=NS(is_ready=unavailable != "unfinished"), our_units=NS(tags=set()),
               assaulting_enemies=[NS(distance_to=lambda _: 4)] if unavailable == "unsafe" else [],
               mineral_line_center=Point2((10, 11)),
               behind_mineral_position_center=Point2((10, 15)),
               our_workers=[] if unavailable == "unmanned" else [
                   NS(type_id=worker.type_id, is_constructing_scv=unavailable == "building", distance_to=lambda _: 2)])
    micro.zone_manager.our_zones = [other, local]
    micro.zone_manager.our_zones_with_minerals = [other]
    assert solve(micro, bc, command, health=90).position == waypoint
    assert calls == [(bc.position, local.mineral_line_center)]
    micro.move_type = MoveType.PanicRetreat
    assert solve(micro, bc, command, loop=10, health=90).position == command.position
    assert len(calls) == 1


@pytest.mark.parametrize("reason", ["danger", "unstaffed", "distant", "unfinished"])
def test_local_repair_exception_still_allows_emergency_jump(reason):
    micro, bc, worker, command, *_ = critical_scene(jump_ready=True)
    worker.is_constructing_scv = False
    if reason == "distant":
        worker.position = Point2((40, 10))
    micro.zone_manager.our_zones = [
        NS(our_townhall=NS(is_ready=reason != "unfinished"), mineral_line_center=Point2((10, 11)),
           assaulting_enemies=[NS(distance_to=lambda _: 4)] if reason == "danger" else [],
           our_units=micro.ai.units, our_workers=[] if reason == "unstaffed" else [worker])
    ]
    assert solve(micro, bc, command, health=100).ability == A.EFFECT_TACTICALJUMP


def test_distant_attack_does_not_pull_ship_away_from_staffed_expansion():
    micro, bc, worker, command, *_ = critical_scene(jump_ready=True)
    worker.is_constructing_scv = False
    worker.position = Point2((20, 10))
    zone = NS(our_townhall=NS(is_ready=True), mineral_line_center=Point2((22, 10)), our_units=micro.ai.units,
              our_workers=[worker], assaulting_enemies=[NS(distance_to=lambda _: 26)])
    micro.zone_manager.our_zones = [zone]
    micro.move_type = MoveType.PanicRetreat
    assert solve(micro, bc, command, health=123).position == command.position


def test_ready_jump_uses_safe_staffed_expansion_after_losing_main_workers():
    micro, bc, worker, command, *_ = critical_scene(jump_ready=True)
    worker.is_constructing_scv = False
    worker.position = Point2((37, 12))
    site = Point2((37, 10))
    micro.zone_manager.our_zones = [
        NS(our_townhall=NS(is_ready=True), mineral_line_center=micro.ai.start_location, our_units=micro.ai.units,
           our_workers=[], assaulting_enemies=[]),
        NS(our_townhall=NS(is_ready=True), mineral_line_center=site, our_units=NS(tags=set()),
           our_workers=[worker], assaulting_enemies=[]),
    ]
    action = solve(micro, bc, command, health=123)
    assert action.ability == A.EFFECT_TACTICALJUMP and action.position == site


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
