"""New deployment-recovery movement must use the current dynamic ground map.

Actual98745 Tank -> registered MicroDefendTanks/MissionRules -> real GCM ->
BenchBot.do. A local fake final queue replaces networking; Sc2Map is real.
"""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.unit.test_overseer_execution import scene as native_scene, ABILITIES
from sc2.game_data import AbilityData
from sc2.ids.ability_id import AbilityId as A
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2, Rect
from sc2.units import Units
from sc2pathlib import PathFinder
from sc2pathlib.map import Sc2Map
from sc2pathlib.mappings import MapType
from s2clientprotocol import data_pb2
from sharpy.combat import Action, MoveType, NoAction
from sharpy.combat.group_combat_manager import GroupCombatManager
from sharpy.managers.core.pathing_manager import PathingManager


def setup(monkeypatch, *, block=False, failed=True, pending=False):
    setup = native_scene(monkeypatch, kind=U.SIEGETANK,
                         orders=[A.SIEGEMODE_SIEGEMODE] if pending else [])
    tank, bot, micro = setup.actor, setup.bot, setup.micro
    tank._proto.radius = .875
    tank.cache.clear()
    enemy = bot.enemy_units[0]
    enemy._proto.pos.x = 30
    enemy._proto.radius = .375
    enemy.cache.clear()
    bot.all_own_units = bot.units + bot.structures
    bot.state.action_errors = [NS(unit_tag=tank.tag, ability_id=388, result=208)] if failed else []
    for ability in [A.SIEGEMODE_SIEGEMODE, A.UNSIEGE_UNSIEGE]:
        row = ABILITIES[ability.value]
        bot._game_data.abilities[ability.value] = AbilityData(None, data_pb2.AbilityData(
            ability_id=ability.value, remaps_to_ability_id=row["remaps_to_ability_id"], target=int(row["target"])))
    micro.zone_manager = NS(expansion_zones=[NS(ramp=NS(bottom_center=Point2((55, 55))))])
    status = micro.get_siege_status(tank)
    status.requested_status, status.requested_time = A.SIEGEMODE_SIEGEMODE, 0
    grid = np.zeros((64, 64), dtype=np.uint8)
    grid[4:60, 4:60] = 1
    pather = PathingManager()
    pather.path_finder_terrain = PathFinder(grid.T)
    pather.map = Sc2Map(grid, grid, grid * 191, Rect((4, 4, 56, 56)))
    pather._debug = False
    if block:
        pather.map.create_block((22, 32), (1, 56))
    bot.in_pathing_grid = lambda point: 0 <= point.x < 64 and 0 <= point.y < 64 and bool(grid[int(point.y), int(point.x)])
    micro.pather = pather
    setup.group.ground_units = Units([tank], bot)
    combat = object.__new__(GroupCombatManager)
    combat.ai, combat.unit_values, combat.pather = bot, micro.unit_values, pather
    combat.rules, combat.enemy_groups, combat._debug = setup.rules, [], False

    def drive():
        bot.actions.clear()
        combat.action_to(setup.group, Point2((50, 20)), MoveType.Assault, True)
        return bot.actions[0] if bot.actions else None

    return NS(bot=bot, tank=tank, micro=micro, combat=combat, map=pather.map, drive=drive)


def test_attack_siege_reaches_native_queue_on_first_visible_frame(monkeypatch):
    case = setup(monkeypatch, failed=False)
    case.micro.get_siege_status(case.tank).clear_order()
    case.combat.rules.immediate_attack_siege = True
    assert case.drive().ability == A.SIEGEMODE_SIEGEMODE


def exact_current_path(setup, target):
    path = setup.map.find_path(MapType.Ground, tuple(setup.tank.position), tuple(target))[0]
    from math import floor
    expected = tuple(floor(value + .5) for value in target)
    return bool(path) and tuple(path[-1]) == expected


def advance_observation(setup):
    setup.bot.state.game_loop += 10
    # Native Units are refreshed each controller observation. Reusing an old
    # Unit.game_loop would make all enemies memory and test a different path.
    for unit in setup.bot.units + setup.bot.structures + setup.bot.enemy_units + setup.bot.enemy_structures:
        unit.game_loop = setup.bot.state.game_loop
        unit.cache.clear()


def test_failed_deployment_does_not_dispatch_a_dynamic_blocked_or_snapped_goal(monkeypatch):
    setup_ = setup(monkeypatch, block=True)
    command = setup_.drive()
    assert command is not None and command.ability == A.MOVE_MOVE
    assert setup_.bot.in_pathing_grid(command.target)  # Static grid alone says yes.
    assert exact_current_path(setup_, command.target)


def test_new_dynamic_block_invalidates_the_saved_recovery_goal_next_frame(monkeypatch):
    setup_ = setup(monkeypatch)
    first = setup_.drive()
    assert first.ability == A.MOVE_MOVE and exact_current_path(setup_, first.target)
    setup_.map.create_block((22, 32), (1, 56))
    setup_.bot.state.action_errors = []
    advance_observation(setup_)
    second = setup_.drive()
    assert second.ability == A.MOVE_MOVE
    assert second.target != first.target and exact_current_path(setup_, second.target)


def test_stale_unreachable_relocation_is_not_repeated_indefinitely(monkeypatch):
    setup_ = setup(monkeypatch, block=True)
    setup_.bot._bench_siege_relocations = {setup_.tank.tag: Point2((23.5, 20))}
    assert not exact_current_path(setup_, Point2((23.5, 20)))
    setup_.bot.state.action_errors = []
    commands = []
    for _ in range(3):
        command = setup_.drive()
        commands.append(command)
        advance_observation(setup_)
    assert all(command.ability == A.MOVE_MOVE and exact_current_path(setup_, command.target) for command in commands)


def test_connected_recovery_still_moves_then_releases_the_normal_siege_proposal(monkeypatch):
    setup_ = setup(monkeypatch)
    first = setup_.drive()
    assert first.ability == A.MOVE_MOVE and exact_current_path(setup_, first.target)
    setup_.bot.state.action_errors = []
    setup_.tank._proto.pos.x, setup_.tank._proto.pos.y = first.target
    setup_.tank.cache.clear()
    second = setup_.drive()
    assert second.ability == A.SIEGEMODE_SIEGEMODE


@pytest.mark.parametrize("priority", ["ready_shot", "pending"])
def test_recovery_keeps_current_ready_shot_or_observed_pending_priority(monkeypatch, priority):
    setup_ = setup(monkeypatch, block=True, pending=priority == "pending")
    if priority == "ready_shot":
        enemy = setup_.bot.enemy_units[0]
        enemy._proto.pos.x = 24
        enemy.cache.clear()
    command = setup_.drive()
    if priority == "pending":
        assert command is None
    else:
        assert command.ability == A.ATTACK and command.target is setup_.bot.enemy_units[0]


def test_no_native_deployment_error_does_not_add_recovery_movement(monkeypatch):
    setup_ = setup(monkeypatch, block=True, failed=False)
    assert setup_.drive().ability == A.SIEGEMODE_SIEGEMODE
