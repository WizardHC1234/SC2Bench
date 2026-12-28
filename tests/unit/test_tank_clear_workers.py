"""A clear search should keep a mobile gun after a target vanished during deployment."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from tests.unit.test_tank_siege_contact import A, U, MoveType, Point2, Units, after_stagger, mission, scene, soldier


def passing_workers(kind=U.SCV):
    workers = [soldier(tag, kind, (x, 10), ground_range=.1, air_range=0)
               for tag, x in [(2, 20), (3, 21)]]
    micro, tank, command = scene(enemies=workers)
    micro.rules.clearing_objectives = True
    micro.ai._enemy_units_previous_map = {
        w.tag: NS(position=w.position.offset((0, 1.7))) for w in workers
    }
    return micro, tank, command


def empty_deployment(micro, tank, command):
    # Kairos Harder Macro: the fortress died before the first siege shot.
    workers = micro.enemies_near_by
    fortress = soldier(4, U.PLANETARYFORTRESS, (20.5, 10), movement_speed=0, is_structure=True)
    micro.enemies_near_by = Units([fortress], micro.ai)
    assert after_stagger(micro, tank, command).ability == A.SIEGEMODE_SIEGEMODE
    tank.type_id = U.SIEGETANKSIEGED
    micro.enemies_near_by = Units([], micro.ai)
    micro.ai.time += 70 / 22.4
    assert micro.unit_solve_combat(tank, command).ability == A.UNSIEGE_UNSIEGE
    tank.type_id = U.SIEGETANK
    micro.ai.time += 80 / 22.4
    micro.enemies_near_by = workers


@pytest.mark.parametrize("kind", [U.SCV, U.PROBE, U.DRONE])
def test_clear_breaks_an_empty_siege_cycle_for_passing_workers(kind):
    micro, tank, command = passing_workers(kind)
    empty_deployment(micro, tank, command)
    # The tag-based deployment delay alone used to expire and trigger another siege.
    result = after_stagger(micro, tank, command)
    assert result.is_attack and result.ability is None
    assert micro.get_siege_status(tank).requested_status is None
    tank.position = Point2((13, 10))
    assert after_stagger(micro, tank, command).ability is None


@pytest.mark.parametrize("case", [
    "first", "stationary", "firing", "unknown", "army", "structure", "expired", "attack", "defense", "unrelated",
])
def test_clear_does_not_suppress_other_deployments(case):
    micro, tank, command = passing_workers()
    if case != "first":
        empty_deployment(micro, tank, command)
    if case == "stationary":
        micro.ai._enemy_units_previous_map[2].position = micro.enemies_near_by[0].position
    elif case == "firing":
        micro.enemies_near_by[0].weapon_cooldown = 5
    elif case == "unknown":
        micro.ai._enemy_units_previous_map.pop(2)
    elif case == "army":
        micro.enemies_near_by.append(soldier(4, U.MARINE, (21, 10)))
    elif case == "structure":
        micro.enemies_near_by.append(soldier(4, U.BUNKER, (21, 10), is_structure=True))
    elif case == "expired":
        micro.ai.time += 12
    elif case in {"attack", "defense", "unrelated"}:
        del micro.rules.clearing_objectives
        micro.rules.immediate_attack_siege = case == "attack"
        micro.rules.defense_goal = tank.position if case == "defense" else None
        micro.rules.regroup = case != "unrelated"
    assert after_stagger(micro, tank, command).ability == A.SIEGEMODE_SIEGEMODE


def test_clear_keeps_real_contact_after_multiple_empty_deployments():
    micro, tank, command = passing_workers()
    empty_deployment(micro, tank, command)
    empty_deployment(micro, tank, command)
    micro.enemies_near_by = Units([soldier(4, U.MARINE, (21, 10))], micro.ai)
    assert after_stagger(micro, tank, command).ability == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("retreat", [MoveType.DefensiveRetreat, MoveType.PanicRetreat])
def test_retreat_still_packs_up_after_a_clear_miss(retreat):
    micro, tank, command = passing_workers()
    empty_deployment(micro, tank, command)
    tank.type_id = U.SIEGETANKSIEGED
    micro.move_type = retreat
    micro.enemies_near_by = Units([], micro.ai)
    assert micro.unit_solve_combat(tank, command).ability == A.UNSIEGE_UNSIEGE


def test_clear_marker_only_belongs_to_the_temporary_search_rules():
    micro, tank, command = scene()
    act = mission("clear", own=[tank])
    act._micro_started, act._micro_rules = True, micro.rules
    seen = []
    act.combat = NS(add_unit=lambda _: None, execute=lambda target, move, rules: seen.append(rules))
    asyncio.run(act._drive_combat(act.ai.units, command.target, MoveType.Assault))
    assert seen[0].clearing_objectives
    assert not getattr(act._micro_rules, "clearing_objectives", False)
