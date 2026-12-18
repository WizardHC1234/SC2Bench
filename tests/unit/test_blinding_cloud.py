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


def test_only_visible_effect_without_debuff_keeps_focus(monkeypatch):
    s = setup_cloud(monkeypatch)
    del s.actor._proto.buff_ids[:]
    s.actor.cache.clear()
    result = s.drive()
    assert result.is_attack and result.target == s.bot.enemy_units.first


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
