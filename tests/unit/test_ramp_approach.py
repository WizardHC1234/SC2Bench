"""Uphill cover is local to an assault and uses only the attacking force."""
import asyncio
from types import SimpleNamespace as NS

import pytest

from tests.unit.test_combat_execution import UnitStub, mission
from sc2.ids.ability_id import AbilityId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.combat import MoveType
from sc2bench_env.backends.sharpy.combat_actions import detector_approach
from sc2bench_env.backends.sharpy.ramp_approach import ramp_cover, _safe_flight
from sc2bench_env.backends.sharpy.micro import build_combat_micro_rules


GOAL = Point2((30, 0))


def troop(tag, kind, x, **kwargs):
    unit = UnitStub(tag, kind, position=(x, 0), sight_range=10, ground_range=13, radius=.8,
                    weapon_cooldown=0, **kwargs)
    unit.is_using_ability = lambda _: False
    unit.target_in_range = lambda e, bonus=0: unit.distance_to(e) <= 5 + bonus
    return unit


def approach(units, enemies=()):
    act = mission(own=units)
    ramp = NS(top_center=Point2((16, 0)), bottom_center=Point2((12, 0)),
              points={Point2((x, 0)) for x in range(12, 17)}, lower={Point2((12, 0))})
    act.ai.game_info = NS(map_ramps=[ramp])
    act.ai.game_data = NS(units={kind.value: NS(_proto=NS(sight_range=14))
                                 for kind in (U.OBSERVERSIEGEMODE, U.OVERSEERSIEGEMODE)})
    act.ai.get_terrain_height = lambda point: 207 if point.x >= 16 else 191
    act.ai.is_visible = lambda point: False
    act.ai.all_enemy_units = enemies
    finder = NS(find_path=lambda start, target: ([(x, 0) for x in range(25)], 24))
    act.combat = NS(pather=NS(path_finder_terrain=finder))
    return act


@pytest.mark.parametrize("ground,air", [(U.STALKER, U.OBSERVER), (U.ROACH, U.OVERSEER),
                                        (U.MARINE, U.VIKINGFIGHTER), (U.MARINE, U.RAVEN),
                                        (U.MARAUDER, U.MEDIVAC)])
def test_one_nearby_aircraft_can_see_crest_from_low_side(ground, air):
    units = [troop(1, ground, 0), troop(2, air, 1, flying=True), troop(3, air, -1, flying=True)]
    act = approach(units)
    plan = ramp_cover(act, units, GOAL)
    assert [tag for tag, p in plan.aircraft.items() if p.x > 0] == [2]
    assert 0 < plan.aircraft[2].x < 16
    assert plan.aircraft[2].distance_to(Point2((16, 0))) <= (14 if air in {U.OBSERVER, U.OVERSEER} else 10)
    assert not plan.guns and not plan.screen
    assert ramp_cover(act, units, Point2((-20, 0))) is None
    units[0].position = Point2((17, 0))
    assert ramp_cover(act, units, GOAL) is None


@pytest.mark.parametrize("air", [U.OBSERVER, U.OVERSEER])
def test_detectors_can_deploy_in_place_when_the_crest_is_covered(air):
    units = [troop(1, U.ROACH, 0), troop(2, air, 3, flying=True)]
    act = approach(units)
    assert not ramp_cover(act, units, GOAL).aircraft
    units[1].position = Point2((0, 0))
    act.ai.is_visible = lambda _: True
    assert not ramp_cover(act, units, GOAL).aircraft


@pytest.mark.parametrize("ground,air", [(U.STALKER, U.OBSERVER), (U.ROACH, U.OVERSEER)])
def test_lagging_detector_stays_behind_front_and_preserves_detection(ground, air):
    front, detector = troop(1, ground, 9), troop(2, air, -2, flying=True)
    units = [front, detector]
    plan = ramp_cover(approach(units), units, GOAL)
    micro = NS(rules=NS(ramp_cover=plan), move_type=MoveType.Assault, enemies_near_by=[])
    point = detector_approach(micro, detector).position
    assert detector.position.x < point.x < front.position.x
    micro.enemies_near_by = [NS(is_cloaked=False, is_burrowed=True)]
    assert detector_approach(micro, detector) is None


def test_infantry_do_not_wait_on_silent_tanks_or_leave_moving_tanks_exposed():
    tank = troop(1, U.SIEGETANK, 0)
    infantry = [troop(i, U.MARINE, i) for i in (2, 3, 4, 5)]
    units = [tank, *infantry]
    act = approach(units)
    assert ramp_cover(act, units, GOAL).screen == {2, 3}
    act.ai.time += 3
    assert not ramp_cover(act, units, GOAL).screen
    tank.type_id = U.SIEGETANKSIEGED
    tank.target_in_range = lambda _: True
    units.append(troop(6, U.VIKINGFIGHTER, 0, flying=True))
    act.ai.all_enemy_units = [troop(7, U.SIEGETANKSIEGED, 15)]
    assert not ramp_cover(act, units, GOAL).screen
    tank.weapon_cooldown = 1
    assert ramp_cover(act, units, GOAL).screen == {2, 3, 4, 5}


def test_deployed_guns_without_air_only_get_one_acquisition_update():
    units = [troop(1, U.SIEGETANKSIEGED, 0), troop(2, U.SIEGETANKSIEGED, -3)]
    act = approach(units)
    assert ramp_cover(act, units, GOAL).guns == {1}
    act.ai.time += .45
    assert not ramp_cover(act, units, GOAL).guns


@pytest.mark.parametrize("air", [None, U.MEDIVAC, U.VIKINGFIGHTER])
def test_front_reaches_ramp_while_tank_is_packing_up(air):
    tank = troop(1, U.SIEGETANK, -11)
    tank.is_using_ability = lambda ability: ability == AbilityId.UNSIEGE_UNSIEGE
    infantry = [troop(i, U.MARINE, i - 7) for i in (2, 3, 4, 5)]
    units = [tank, *infantry]
    if air:
        units.append(troop(6, air, -6, flying=True))
    act = approach(units)
    plan = ramp_cover(act, units, GOAL)
    assert plan.screen == ({2, 3, 4, 5} if air else {2, 3})
    assert not plan.guns
    assert bool(plan.aircraft) == bool(air)
    if air:
        assert plan.aircraft[6].x > infantry[-1].position.x
    act.ai.time += 3
    assert bool(ramp_cover(act, units, GOAL).screen) == bool(air)
    act.ai.is_visible = lambda _: True
    assert not ramp_cover(act, units, GOAL).screen
    act.ai.is_visible = lambda _: False
    act.ai.time += 3
    assert not ramp_cover(act, units, GOAL).screen


@pytest.mark.parametrize("worker", [U.SCV, U.PROBE, U.DRONE])
def test_worker_beyond_range_does_not_draw_the_column_uphill(worker):
    tank = troop(1, U.SIEGETANK, -11)
    units = [tank] + [troop(i, U.MARINE, i - 7) for i in (2, 3, 4, 5)]
    enemy = troop(6, worker, 1.5)
    act = approach(units, [enemy])
    assert ramp_cover(act, units, GOAL).screen == {2, 3}
    enemy.position = Point2((1, 0))
    assert ramp_cover(act, units, GOAL).screen == {2}
    units[1].weapon_cooldown = 1
    assert not ramp_cover(act, units, GOAL).screen


def test_march_hold_does_not_override_ramp_cover():
    units = [troop(1, U.SIEGETANK, -11)] + [troop(i, U.MARINE, i - 7) for i in (2, 3, 4, 5)]
    act = approach(units)
    rules = build_combat_micro_rules()
    act._micro_rules, act._micro_started = rules, True
    act._units_to_keep_with_army = lambda *args: ([units[1]], Point2((-8, 0)))
    driven = []
    act.combat.add_unit = lambda unit: driven.append(unit.tag)
    act.combat.execute = lambda target, movement, active: None
    asyncio.run(act._drive_combat(act.ai.units, GOAL, MoveType.Assault))
    assert 2 in driven and not units[1].commands


@pytest.mark.parametrize("kind", [U.ZEALOT, U.ZERGLING, U.STALKER, U.HYDRALISK])
def test_ground_attack_without_spotters_keeps_native_micro(kind):
    units = [troop(1, kind, 0)]
    assert ramp_cover(approach(units), units, GOAL) is None


def test_passengers_unrelated_terrain_and_active_air_defense():
    units = [troop(1, U.MARINE, 0), troop(2, U.MEDIVAC, 0, flying=True, cargo_used=2)]
    act = approach(units)
    assert not ramp_cover(act, units, GOAL).aircraft
    units[1].cargo_used = 0
    turret = troop(3, U.MISSILETURRET, 4, air_weapon=True)
    act.ai.all_enemy_units = [turret]
    assert not ramp_cover(act, units, GOAL).aircraft
    assert not _safe_flight(Point2((0, 0)), Point2((8, 0)), [(turret, 2)])
    assert _safe_flight(Point2((3, 0)), Point2((0, 0)), [(turret, 2)])
    turret.is_snapshot = True
    assert ramp_cover(act, units, GOAL).aircraft
    act.combat.pather.path_finder_terrain.find_path = lambda *_: ([(14, 20)], 20)
    assert ramp_cover(act, units, GOAL) is None


def test_forward_guns_only_and_no_permanent_wait_or_override_of_contact():
    units = [troop(1, U.SIEGETANKSIEGED, 0), troop(2, U.SIEGETANKSIEGED, -3),
             troop(3, U.VIKINGFIGHTER, 0, flying=True), troop(4, U.MARINE, 1),
             troop(5, U.MARINE, 8)]
    act = approach(units, [troop(6, U.ZERGLING, 10)])
    plan = ramp_cover(act, units, GOAL)
    assert plan.guns == {1} and plan.screen == {4}
    act.ai.time += 4
    plan = ramp_cover(act, units, GOAL)
    assert not plan.guns and not plan.screen


@pytest.mark.parametrize("style,move", [("attack", MoveType.DefensiveRetreat),
                                       ("defend", MoveType.Assault), ("clear", MoveType.Assault)])
def test_defense_search_and_retreat_never_wait_for_vision(style, move):
    act = approach([troop(1, U.MARINE, 0), troop(2, U.VIKINGFIGHTER, 0, flying=True)])
    act.style = style
    rules = build_combat_micro_rules()
    act._micro_rules, act._micro_started = rules, True
    seen = []
    act.combat.add_unit = lambda unit: None
    act.combat.execute = lambda target, movement, active: seen.append(active.ramp_cover)
    asyncio.run(act._drive_combat(act.ai.units, GOAL, move))
    assert seen == [None] and rules.ramp_cover is None
