"""Blinding Cloud responses through the registered combat rules and ground map."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.unit.test_overseer_execution import scene
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.buff_id import BuffId
from sc2.ids.effect_id import EffectId
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2, Rect
from sc2pathlib.map import Sc2Map
from sharpy.combat import Action, MoveType, NoAction
from sc2bench_env.backends.sharpy.combat_actions import SafetyRetreatAction


def setup_cloud(monkeypatch, kind=U.HYDRALISK, **kwargs):
    s = scene(monkeypatch, kind=kind, **kwargs)
    s.actor._proto.buff_ids.append(BuffId.BLINDINGCLOUD.value)
    s.actor.cache.clear()
    s.bot.state.effects = [NS(id=EffectId.BLINDINGCLOUDCP, radius=2, positions={s.actor.position})]
    grid = np.ones((64, 64), dtype=np.uint8)
    s.micro.pather.map = Sc2Map(grid, grid, grid * 191, Rect((4, 4, 56, 56)))
    s.bot.in_pathing_grid = lambda point: True
    return s


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK, U.ROACH])
@pytest.mark.parametrize("formation", ["legacy", "roles"])
def test_mobile_ranged_uses_move_then_resumes_focus(monkeypatch, kind, formation):
    s = setup_cloud(monkeypatch, kind)
    s.rules.terran_formation = formation
    result = s.drive()
    assert s.bot.actions[0].ability == A.MOVE_MOVE
    assert result.position.x < s.actor.position.x  # enemy is to the east
    assert s.actor.distance_to(result.position) > 2 + s.actor.radius
    assert not s.micro.focus_fired

    del s.actor._proto.buff_ids[:]
    s.actor.cache.clear()
    enemy = s.bot.enemy_units.first
    resumed = s.micro.unit_solve_combat(s.actor, Action(Point2((50, 20)), True))
    assert resumed.is_attack and resumed.target == enemy
    assert s.micro.focus_fired[enemy.tag] > 0


def test_overlap_dynamic_block_and_station_boundaries(monkeypatch):
    s = setup_cloud(monkeypatch)
    s.bot.state.effects[0].positions.add(Point2((18, 20)))
    s.micro.pather.map.create_block((20, 18), (56, 1))
    s.rules.boundary = lambda p: p.x <= 20
    result = s.drive()
    assert not result.is_attack and result.position.y > 20
    assert s.rules.boundary(result.position)
    assert all(result.position.distance_to(c) > 2.5 for c in s.bot.state.effects[0].positions)


def test_avoid_short_exit_into_enemy_when_a_side_exit_is_available(monkeypatch):
    s = setup_cloud(monkeypatch)
    s.bot.state.effects[0].positions = {Point2((18, 20))}
    enemy = s.bot.enemy_units.first
    result = s.drive()
    assert not result.is_attack
    assert result.position.distance_to(enemy.position) >= s.actor.distance_to(enemy)


@pytest.mark.parametrize("kind", [U.ROACH, U.HYDRALISK])
def test_cloud_exit_looks_past_an_occupied_edge_in_a_narrow_lane(monkeypatch, kind):
    from sc2.unit import Unit
    from s2clientprotocol.raw_pb2 import Unit as RawUnit

    s = setup_cloud(monkeypatch, kind)
    origin = s.actor.position
    s.rules.boundary = lambda p: abs(p.y - origin.y) < .1
    # The closest point outside the cloud is in the middle of the rear row.
    raw = RawUnit()
    raw.CopyFrom(s.actor._proto)
    raw.tag = 4
    raw.pos.x = origin.x - 2.75
    ally = Unit(raw, s.bot)
    s.bot.units.append(ally)
    exit_point = s.rules._cloud_exit(s.micro, s.actor, [(origin, 2.5)])
    assert exit_point.x < ally.position.x
    assert ally.distance_to(exit_point) >= ally.radius + s.actor.radius
    assert s.actor.distance_to(exit_point) <= 4.25


@pytest.mark.parametrize("kind", [U.ROACH, U.HYDRALISK])
def test_cloud_exit_reservations_last_one_frame(monkeypatch, kind):
    s = setup_cloud(monkeypatch, kind, enemies=False)
    clouds = [(s.actor.position, 2.5)]
    first = s.rules._cloud_exit(s.micro, s.actor, clouds)
    s.rules._cloud_exits[4] = s.rules._cloud_exits.pop(s.actor.tag)
    second = s.rules._cloud_exit(s.micro, s.actor, clouds)
    assert second.distance_to(first) >= 2 * s.actor.radius
    s.bot.state.game_loop += 10
    assert s.rules._cloud_exit(s.micro, s.actor, clouds) == first


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK, U.ROACH])
@pytest.mark.parametrize("side", [-1, 1])
def test_near_edge_beats_a_longer_exit_through_the_pack(monkeypatch, kind, side):
    s = setup_cloud(monkeypatch, kind)
    # Enemy to the east, allies to the west and a clear exit on the flank.
    center = s.actor.position.offset((0, -side))
    s.bot.state.effects[0].positions = {center}
    s.group.center = s.actor.position.offset((-5, 0))
    result = s.drive()
    assert s.bot.actions[0].ability == A.MOVE_MOVE
    assert s.actor.distance_to(result.position) < 2
    assert result.position.distance_to(center) > 2 + s.actor.radius
    assert result.position.distance_to(s.bot.enemy_units.first.position) >= s.actor.distance_to(s.bot.enemy_units.first)


def test_only_visible_effect_without_debuff_keeps_focus(monkeypatch):
    s = setup_cloud(monkeypatch)
    del s.actor._proto.buff_ids[:]
    s.actor.cache.clear()
    result = s.drive()
    assert result.is_attack and result.target == s.bot.enemy_units.first


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_cloud_limits_observed_weapon_reach_until_buff_expires(monkeypatch, kind):
    from sc2bench_env.backends.sharpy.combat_observation import observe_group_activity
    from sc2bench_env.backends.sharpy.state_reader import _zone_has_visible_weapon_threat

    s = setup_cloud(monkeypatch, kind)
    target = s.bot.enemy_units.first
    values = s.micro.unit_values
    zone = NS(our_units=[target])

    def check(expected):
        facts = observe_group_activity([s.actor], [target], [], unit_values=values)
        assert facts["visible_enemy_nearby"]["units"] == 1
        assert facts.get("target_in_range", False) is expected
        for source in (values, None):
            assert _zone_has_visible_weapon_threat(zone, [s.actor], source) is expected

    check(False)
    target._proto.pos.x = s.actor.position.x + s.actor.radius + target.radius
    target.cache.clear()
    check(True)
    target._proto.pos.x += .125
    target.cache.clear()
    check(False)
    del s.actor._proto.buff_ids[:]
    s.actor.cache.clear()
    check(True)


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK])
def test_unaffected_member_still_covers_the_target(monkeypatch, kind):
    from sc2.unit import Unit
    from s2clientprotocol.raw_pb2 import Unit as RawUnit
    from sc2bench_env.backends.sharpy.combat_observation import observe_group_activity

    s = setup_cloud(monkeypatch, kind)
    raw = RawUnit()
    raw.CopyFrom(s.actor._proto)
    raw.tag = 4
    del raw.buff_ids[:]
    ally = Unit(raw, s.bot)
    for members in ([s.actor, ally], [ally, s.actor]):
        facts = observe_group_activity(members, s.bot.enemy_units, [], unit_values=s.micro.unit_values)
        assert facts["visible_enemy_nearby"]["units"] == 1
        assert facts["target_in_range"]


@pytest.mark.parametrize("kind", [U.ZERGLING, U.SIEGETANKSIEGED, U.LURKERMPBURROWED, U.BANSHEE])
def test_non_mobile_melee_and_air_keep_original_action(monkeypatch, kind):
    s = setup_cloud(monkeypatch, kind)
    action = Action(s.bot.enemy_units.first, True)
    assert s.rules.solve_unit_action(s.micro, s.actor, action, lambda *_: action) is action


def test_preserve_cast_retreat_and_no_action(monkeypatch):
    s = setup_cloud(monkeypatch)
    for action in (Action(None, False, A.BURROWDOWN_HYDRALISK), NoAction(),
                   SafetyRetreatAction(Point2((10, 10)))):
        assert s.rules.solve_unit_action(s.micro, s.actor, action, lambda *_: action) is action
    for mode in (MoveType.PanicRetreat, MoveType.DefensiveRetreat):
        s.micro.move_type = mode
        action = Action(Point2((10, 10)), False)
        assert s.rules.solve_unit_action(s.micro, s.actor, action, lambda *_: action) is action


def test_no_exit_or_lingering_buff_keeps_original_action(monkeypatch):
    s = setup_cloud(monkeypatch)
    s.micro.group = s.group
    action = Action(s.bot.enemy_units.first, True)
    s.bot.in_pathing_grid = lambda p: False
    assert s.rules.solve_unit_action(s.micro, s.actor, action, lambda *_: action) is action
    s.bot.in_pathing_grid = lambda p: True
    s.bot.state.effects[0].positions = {Point2((25, 20))}
    assert s.rules.solve_unit_action(s.micro, s.actor, action, lambda *_: action) is action


@pytest.mark.parametrize("kind", [U.MARINE, U.STALKER, U.HYDRALISK, U.ROACH])
@pytest.mark.parametrize("formation", ["legacy", "roles"])
def test_edge_hold_allows_native_fire_and_releases_after_cloud(monkeypatch, kind, formation):
    s = setup_cloud(monkeypatch, kind)
    s.rules.terran_formation = formation
    s.bot.state.effects[0].positions = {Point2((23, 20))}
    del s.actor._proto.buff_ids[:]
    s.actor.cache.clear()
    result = s.drive()
    assert result.ability == A.HOLDPOSITION_HOLD
    assert s.bot.actions[0].ability == A.HOLDPOSITION_HOLD
    assert not s.micro.focus_fired

    s.actor._proto.orders.add(ability_id=A.HOLDPOSITION_HOLD.value)
    s.actor.cache.clear()
    command = Action(Point2((50, 20)), True)
    assert isinstance(s.micro.unit_solve_combat(s.actor, command), NoAction)
    s.bot.state.effects.clear()
    resumed = s.micro.unit_solve_combat(s.actor, command)
    assert resumed.is_attack and resumed.target == s.bot.enemy_units.first


def test_edge_keeps_safe_paths_and_avoids_crossing_without_a_debuff(monkeypatch):
    s = setup_cloud(monkeypatch)
    s.bot.state.effects[0].positions = {Point2((23, 20))}
    del s.actor._proto.buff_ids[:]
    s.actor.cache.clear()
    for point in [(18, 20), (20, 28), (20.1, 20)]:
        move = Action(Point2(point), False)
        assert s.rules.solve_unit_action(s.micro, s.actor, move, lambda *_: move) is move
    for attack in (False, True):
        move = Action(Point2((50, 20)), attack)
        assert s.rules.solve_unit_action(s.micro, s.actor, move, lambda *_: move).ability == A.HOLDPOSITION_HOLD
    s.bot.state.effects[0].positions = {Point2((30, 20))}
    assert s.rules.solve_unit_action(s.micro, s.actor, move, lambda *_: move) is move


def test_new_cloud_over_a_holding_unit_still_allows_escape(monkeypatch):
    s = setup_cloud(monkeypatch, orders=(A.HOLDPOSITION_HOLD,))
    result = s.drive()
    assert not result.is_attack and s.bot.actions[0].ability == A.MOVE_MOVE
    assert s.actor.distance_to(result.position) > 2 + s.actor.radius


def bile_scene(monkeypatch, kind=U.ROACH, *, hostile=True, offset=0):
    s = setup_cloud(monkeypatch, kind)
    del s.actor._proto.buff_ids[:]
    s.actor.cache.clear()
    center = s.actor.position.offset((offset, 0))
    s.bot.state.effects = [NS(id=EffectId.RAVAGERCORROSIVEBILECP, radius=.5,
                              positions={center}, is_enemy=hostile)]
    return s


@pytest.mark.parametrize("kind", [U.ROACH, U.HYDRALISK])
def test_bile_warning_ends_before_damage_and_station_order_resumes(monkeypatch, kind):
    s = bile_scene(monkeypatch, kind)
    hold = Action(None, False, A.HOLDPOSITION_HOLD)
    choose = lambda: s.rules.solve_unit_action(s.micro, s.actor, hold, lambda *_: hold)
    assert choose().position.distance_to(s.actor.position) > .5 + s.actor.radius
    s.bot.state.effects.clear()
    s.bot.state.game_loop += 40
    assert choose().position is not None
    s.bot.state.game_loop += 10
    assert choose() is hold


def test_bile_intercepts_pursuit_without_cancelling_safe_shot(monkeypatch):
    s = bile_scene(monkeypatch, offset=2)
    move = Action(Point2((35, 20)), True)
    def focus(*_):
        s.micro.focus_fired[99] = 12
        return move
    result = s.rules.solve_unit_action(s.micro, s.actor, move, focus)
    assert result.ability == A.HOLDPOSITION_HOLD
    assert not s.micro.focus_fired
    shot = Action(s.bot.enemy_units.first, True)
    assert s.rules.solve_unit_action(s.micro, s.actor, shot, lambda *_: shot) is shot
    safe = Action(Point2((17, 20)), False)
    assert s.rules.solve_unit_action(s.micro, s.actor, safe, lambda *_: safe) is safe


def test_bile_does_not_replace_retreat_or_cast(monkeypatch):
    s = bile_scene(monkeypatch)
    for action in (Action(None, False, A.BURROWDOWN_ROACH), SafetyRetreatAction(Point2((10, 10)))):
        assert s.rules.solve_unit_action(s.micro, s.actor, action, lambda *_: action) is action
    for mode in (MoveType.PanicRetreat, MoveType.DefensiveRetreat):
        s.micro.move_type = mode
        action = Action(Point2((10, 10)), False)
        assert s.rules.solve_unit_action(s.micro, s.actor, action, lambda *_: action) is action


@pytest.mark.parametrize("kind, hostile", [(U.ROACH, False), (U.ZERGLING, True),
                                          (U.STALKER, True), (U.MARINE, True)])
def test_bile_keeps_other_units_and_friendly_markers_unchanged(monkeypatch, kind, hostile):
    s = bile_scene(monkeypatch, kind, hostile=hostile)
    move = Action(Point2((35, 20)), True)
    assert s.rules.solve_unit_action(s.micro, s.actor, move, lambda *_: move) is move
