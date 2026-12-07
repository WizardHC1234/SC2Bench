"""A critical BC's shelter command must survive the final mission boundary."""
from types import SimpleNamespace as NS

import pytest

from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sharpy.combat import Action, NoAction
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from tests.unit.test_battlecruiser_repair_wait import scene, order
from tests.unit.test_combat_execution import UnitStub


def guarded_scene(mode="defend", formation="legacy", *, repairing=False):
    micro, bc, worker, _ = scene(worker_orders=[order(A.EFFECT_REPAIR, 1)] if repairing else [])
    bc.health, bc.health_percentage = 100, 100 / 550
    station = Point2((50, 10)) if mode == "home_gather" else Point2((80, 10))
    bc.position = Point2((30, 10)) if mode == "returning_outside" else station
    if repairing:
        bc.position = Point2((0, 0))
    worker.position = bc.position.offset((1, 0))
    micro.ai.all_enemy_units, micro.ai._macro_tasks = [], []
    micro.pather = NS(find_influence_air_path=lambda start, goal: goal)
    rules = MissionMicroRules(terran_formation=formation)
    rules.load_default_methods()
    rules.ai, rules.unit_values = micro.ai, micro.unit_values
    rules.hold_position = True
    rules.compact_station = mode == "home_gather"
    rules.return_point = station
    rules.boundary = lambda p: p.distance_to(station) <= 18
    if formation == "roles":
        rules.formation_context = {"tags": {bc.tag}, "goal": tuple(station)}
    micro.rules = rules
    micro.group = NS(units=Units([bc], micro.ai))
    return micro, bc, Action(station, True), rules


@pytest.mark.parametrize("formation", ["legacy", "roles"])
@pytest.mark.parametrize("mode", ["defend", "returning_outside", "home_gather"])
def test_critical_return_keeps_its_safe_destination_without_changing_the_mission(mode, formation):
    micro, bc, command, rules = guarded_scene(mode, formation)
    station, boundary = rules.return_point, rules.boundary
    result = rules.solve_unit_action(micro, bc, command, micro.unit_solve_combat)
    assert not result.is_attack and result.ability is None
    assert result.position == Point2((0, 0))
    assert command.position == station
    assert rules.return_point == station and rules.boundary is boundary and rules.hold_position
    assert micro.group.units.tags == {bc.tag}


@pytest.mark.parametrize("formation", ["legacy", "roles"])
def test_critical_genuine_repair_at_home_is_not_pulled_back_to_a_distant_station(formation):
    micro, bc, command, rules = guarded_scene(formation=formation, repairing=True)
    first = rules.solve_unit_action(micro, bc, command, micro.unit_solve_combat)
    assert not first.is_attack and first.position == bc.position
    micro.ai.state.game_loop = 10
    bc.health, bc.health_percentage = 105, 105 / 550
    second = rules.solve_unit_action(micro, bc, command, micro.unit_solve_combat)
    assert not second.is_attack and second.position == bc.position


@pytest.mark.parametrize("formation", ["legacy", "roles"])
@pytest.mark.parametrize("attack", [False, True])
@pytest.mark.parametrize("final", [False, True])
def test_ordinary_commands_and_is_final_do_not_bypass_the_mission_leash(formation, attack, final):
    micro, bc, _, rules = guarded_scene(formation=formation)
    ordinary = Action(Point2((0, 0)), attack)
    ordinary.is_final = final
    result = rules.guard_action(bc, ordinary)
    assert not result.is_attack and result.position == rules.return_point


@pytest.mark.parametrize("ability", [A.EFFECT_TACTICALJUMP, A.YAMATO_YAMATOGUN])
@pytest.mark.parametrize("formation", ["legacy", "roles"])
@pytest.mark.parametrize("mode", ["defend", "returning_outside", "repair_home"])
def test_existing_native_spell_channel_still_wins_over_critical_return(ability, formation, mode):
    micro, bc, command, rules = guarded_scene(mode=mode, formation=formation, repairing=mode == "repair_home")
    bc.orders = [order(ability, Point2((0, 0)))]
    result = rules.solve_unit_action(micro, bc, command, micro.unit_solve_combat)
    assert isinstance(result, NoAction)


def test_form_change_lock_still_precedes_a_proposed_critical_return():
    micro, bc, command, rules = guarded_scene()
    proposed = micro.unit_solve_combat(bc, command)
    transforming = UnitStub(99, U.SIEGETANK, orders=[order(A.SIEGEMODE_SIEGEMODE, None)])
    assert isinstance(rules.guard_action(transforming, proposed), NoAction)


@pytest.mark.parametrize("formation", ["legacy", "roles"])
def test_plain_no_action_outside_the_boundary_does_not_bypass_station_control(formation):
    _, bc, _, rules = guarded_scene(mode="returning_outside", formation=formation)
    result = rules.guard_action(bc, NoAction())
    assert not isinstance(result, NoAction)
    assert not result.is_attack and result.position == rules.return_point
