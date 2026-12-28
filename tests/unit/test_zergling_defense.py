"""Close a local ramp fight without turning home defense into pursuit."""
from types import SimpleNamespace

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.combat import Action

from sc2bench_env.backends.sharpy.combat_actions import SafetyRetreatAction
from sc2bench_env.backends.sharpy.gather import HOME_DEFEND_RADIUS
from sc2bench_env.backends.sharpy.micro import MissionMicroRules
from tests.unit.test_combat_execution import UnitStub
from tests.unit.test_home_gather import gather, run


@pytest.fixture
def ramp(monkeypatch):
    # Acropolis, main ramp. Both units are below the plateau at 139.3 s.
    defender = UnitStub(1, U.ZERGLING, position=(136.25, 51.63), sight_range=8)
    enemy = UnitStub(2, U.ZERGLING, position=(138.29, 53.77))
    home = gather([defender])
    home.home_point = lambda: Point2((130.5, 49.5))
    monkeypatch.setattr("sc2bench_env.backends.sharpy.gather.high_ground_side",
                        lambda ai, zone, center, point: point.x < 135)
    home.ai.bench_group0_tags = {defender.tag}
    home.ai.all_enemy_units = [enemy]
    home.roles.set_tasks = lambda *_: None
    home.combat = SimpleNamespace(add_unit=lambda _: None, execute=lambda *_: None)
    home._micro_started = True
    rules = home._micro_rules = MissionMicroRules()
    rules.ai = home.ai
    rules.unit_values = SimpleNamespace(real_range=lambda *_: 1.0)
    run(home)
    return rules, defender, enemy


@pytest.mark.parametrize("focus_fire", [False, True])
def test_home_zergling_keeps_closing_after_crossing_the_ramp(ramp, focus_fire):
    rules, defender, enemy = ramp
    attack = Action(enemy if focus_fire else enemy.position, True)
    for position in [(134.78, 50.59), (136.25, 51.63), (137.8, 53.4)]:
        defender.position = Point2(position)
        assert rules.guard_action(defender, attack) is attack
    rules.ai.all_enemy_units.clear()
    back = rules.guard_action(defender, Action(enemy.position, True))
    assert not back.is_attack and back.position == rules.return_point


@pytest.mark.parametrize("flag", [
    {"is_memory": True}, {"is_snapshot": True}, {"is_visible": False}, {"is_flying": True},
    {"can_be_attacked": False}, {"is_hallucination": True}, {"is_structure": True},
])
def test_home_zergling_needs_a_live_ground_contact(ramp, flag):
    rules, defender, enemy = ramp
    vars(enemy).update(flag)
    back = rules.guard_action(defender, Action(enemy.position, True))
    assert not back.is_attack and back.position == rules.return_point


@pytest.mark.parametrize("unit_offset, enemy_offset, waypoint_offset", [
    (-2, 1, 1), (-2, 1, -1), (-4, -1, 1), (1, -2, -2),
])
def test_home_zergling_stops_at_the_defense_radius(ramp, unit_offset, enemy_offset, waypoint_offset):
    rules, defender, enemy = ramp
    edge = rules.return_point.offset((HOME_DEFEND_RADIUS, 0))
    defender.position = edge.offset((unit_offset, 0))
    enemy.position = edge.offset((enemy_offset, 0))
    back = rules.guard_action(defender, Action(edge.offset((waypoint_offset, 0)), True))
    assert not back.is_attack and back.position == rules.return_point


def test_local_contact_does_not_authorize_an_unrelated_target(ramp):
    rules, defender, enemy = ramp
    scout = UnitStub(3, U.ZERGLING, position=(147, 53))
    rules.ai.all_enemy_units.append(scout)
    back = rules.guard_action(defender, Action(scout, True))
    assert not back.is_attack and back.position == rules.return_point


@pytest.mark.parametrize("kind", [U.ROACH, U.ZEALOT, U.MARINE])
def test_other_defenders_keep_their_plateau_boundary(ramp, kind):
    rules, defender, enemy = ramp
    defender.type_id = kind
    back = rules.guard_action(defender, Action(enemy.position, True))
    assert not back.is_attack and back.position == rules.return_point


def test_assigned_zergling_keeps_its_mission_boundary_and_retreat(ramp):
    home, defender, enemy = ramp
    mission = MissionMicroRules()
    mission.ai, mission.unit_values = home.ai, home.unit_values
    mission.boundary, mission.return_point = home.boundary, home.return_point
    mission.hold_position = mission.compact_station = True
    back = mission.guard_action(defender, Action(enemy.position, True))
    assert not back.is_attack and back.position == mission.return_point
    retreat = SafetyRetreatAction(Point2((120, 40)))
    assert mission.guard_action(defender, retreat) is retreat


def test_edge_scout_must_reenter_but_weapon_contact_wins(ramp):
    rules, guard, scout = ramp
    home = rules.return_point
    guard.position = home.offset((16, 0))
    scout.position = home.offset((21, 0))
    chase = Action(scout, True)
    assert rules.guard_action(guard, chase).position == home
    scout.position = home.offset((19, 0))
    assert rules.guard_action(guard, chase).position == home
    scout.position = home.offset((17.5, 0))
    assert rules.guard_action(guard, chase) is chase
    scout.position = home.offset((21, 0))
    assert rules.guard_action(guard, chase).position == home
    guard.position = home.offset((19, 0))
    scout.position = home.offset((19.5, 0))
    assert rules.guard_action(guard, chase) is chase


def test_only_selected_zealots_chase_lone_worker_below_ramp(ramp):
    rules, guard, scout = ramp
    guard.type_id, scout.type_id = U.ZEALOT, U.PROBE
    chase = Action(scout, True)
    rules.home_scout_hunters = {guard.tag}
    assert rules.guard_action(guard, chase) is chase
    rules.home_scout_hunters = {22, 23}
    assert rules.guard_action(guard, chase).position == rules.return_point
    scout.position = guard.position.offset((.5, 0))
    assert rules.guard_action(guard, chase) is chase
