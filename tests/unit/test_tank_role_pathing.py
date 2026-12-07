"""Role adjustments must preserve real Tank shots and navigable path goals."""
from types import SimpleNamespace as NS

import numpy as np
import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sc2.units import Units
from sc2pathlib import PathFinder
from sc2pathlib.map import Sc2Map
from sc2pathlib.mappings import MapType
from sc2.position import Rect
from sharpy.combat import Action
from sharpy.combat.terran.micro_bio import MicroBio
from sharpy.managers.core.pathing_manager import PathingManager
from tests.unit.test_tank_siege_contact import scene, soldier
from tests.unit.test_ready_shot_priority import actor


def setup(*, position=(5, 5), kind=U.SIEGETANK, mode="roles", island=True, enemies=()):
    base, _, _ = scene(enemies=list(enemies))
    micro = base
    if kind != U.SIEGETANK:
        micro = MicroBio()
        micro.__dict__.update(base.__dict__)
    tank = actor(kind, point=position)
    ally_kind = U.SIEGETANK if kind == U.MARINE else U.MARINE
    marine = actor(ally_kind, tag=99, point=(9, 9))
    rules = micro.rules
    rules.terran_formation = mode
    rules.formation_context = {"tags": {tank.tag, marine.tag}, "goal": (20, 7)}
    rules.ai, rules.unit_values = micro.ai, micro.unit_values
    micro.ai.enemy_units, micro.ai.enemy_structures = list(enemies), []
    grid = np.zeros((32, 32), dtype=np.uint8)
    grid[4:28, 4:28] = 1
    height = grid * 191
    if island:
        grid[4:7, 7:10] = 0
        grid[5, 8] = 1  # A pathable tile enclosed by blocked terrain.
    pathfinder = PathFinder(grid.T)
    pather = PathingManager()
    pather.path_finder_terrain = pathfinder
    pather.map = Sc2Map(grid, grid, height, Rect((4, 4, 24, 24)))
    pather._debug = False
    micro.pather = pather
    micro.group = NS(units=Units([tank, marine], micro.ai))
    micro.ai.in_pathing_grid = lambda point: bool(grid[int(point.y), int(point.x)])
    goal = Point2((20, 7))
    waypoint = pather.find_path(tank.position, goal, 14)
    command = Action(waypoint, True)
    return micro, tank, command, pathfinder


@pytest.mark.parametrize("kind,position", [
    (U.SIEGETANK, (5, 5)), (U.SIEGETANK, (6, 5)),
    (U.MARINE, (5, 5)), (U.MARAUDER, (5, 5)),
])
def test_roles_do_not_replace_a_reachable_tank_waypoint_with_an_isolated_tile(kind, position):
    micro, tank, command, pathfinder = setup(position=position, kind=kind)
    assert pathfinder.find_path(tuple(tank.position), (20, 7))[0]
    assert pathfinder.find_path(tuple(tank.position), tuple(command.position))[0]
    for _ in range(3):
        result = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
        assert micro.ai.in_pathing_grid(result.position)
        # Pathability of one tile is insufficient: the original pather route
        # exists, while an isolated formation point has no connecting route.
        assert pathfinder.find_path(tuple(tank.position), tuple(result.position))[0]
        micro.ai.time += 10 / 22.4


def test_legacy_keeps_the_existing_reachable_waypoint():
    micro, tank, command, pathfinder = setup(mode="legacy")
    result = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    assert result.position == command.position
    assert pathfinder.find_path(tuple(tank.position), tuple(result.position))[0]


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.MARINE, U.MARAUDER])
def test_connected_formation_point_remains_a_valid_local_adjustment(kind):
    micro, tank, command, pathfinder = setup(island=False, kind=kind)
    result = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    assert result.position != command.position and result.is_attack
    assert pathfinder.find_path(tuple(tank.position), tuple(result.position))[0]


@pytest.mark.parametrize("cooldown", [0, 11.5, 12])
def test_mobile_tank_roles_preserve_real_local_shooting_or_cooldown_action(cooldown):
    enemy = soldier(2, position=(10, 5))
    micro, tank, command, _ = setup(island=False, enemies=[enemy])
    tank.weapon_cooldown = cooldown
    micro.pather.find_low_inside_ground = lambda start, target, reach: start.towards(target, -1)
    base = micro.unit_solve_combat(tank, command)
    result = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    assert result.ability == base.ability
    assert result.target == base.target and result.is_attack == base.is_attack
    if cooldown <= 11.5:
        assert result.target is enemy and result.is_attack
    else:
        assert not result.is_attack


def test_new_dynamic_block_rejects_the_adjustment_on_the_next_observation():
    micro, tank, command, _ = setup(island=False)
    first = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    assert first.position != command.position
    micro.pather.map.create_block(tuple(first.position), (3, 3))
    # AI's static terrain tile is still open, but the current pather map now
    # includes a building/rock-style block over the proposed role adjustment.
    assert micro.ai.in_pathing_grid(first.position)
    micro.ai.time += 10 / 22.4
    second = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    assert second.position == command.position


@pytest.mark.parametrize("failure", ["missing_query", "empty", "raises", "wrong_endpoint", "wrong_start"])
def test_unavailable_or_invalid_local_path_query_keeps_the_original_action(failure):
    micro, tank, command, _ = setup(island=False)
    current = micro.pather.map
    if failure == "missing_query":
        micro.pather.map = NS(height_map=current.height_map)
    elif failure == "empty":
        micro.pather.map = NS(height_map=current.height_map, find_path=lambda *args, **kwargs: ([], 0))
    elif failure == "raises":
        def fail(*args, **kwargs):
            raise RuntimeError("local query unavailable")
        micro.pather.map = NS(height_map=current.height_map, find_path=fail)
    elif failure == "wrong_endpoint":
        micro.pather.map = NS(height_map=current.height_map,
            find_path=lambda *args, **kwargs: ([(5, 5), (6, 6)], 1.4142))
    else:
        micro.pather.map = NS(height_map=current.height_map,
            find_path=lambda *args, **kwargs: ([(6, 5), (8, 5)], 2))
    result = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    assert result.position == command.position


def open_map():
    grid = np.zeros((32, 32), dtype=np.uint8)
    grid[4:28, 4:28] = 1
    return Sc2Map(grid, grid, grid * 191, Rect((4, 4, 24, 24)))


def test_actual_sc2_map_fractional_endpoints_use_nearest_cell_with_half_up_rounding():
    current = open_map()
    path, _ = current.find_path(MapType.Ground, (8.5, 8.5), (10.5, 8.5), window=((7, 7), (13, 11)))
    assert path[0] == (9, 9) and path[-1] == (11, 9)
    assert round(8.5) == 8  # Python's tie behavior differs from this API.


def test_actual_sc2_map_same_tile_is_a_single_node_success_with_zero_distance():
    path, distance = open_map().find_path(MapType.Ground, (8.1, 8.1), (8.2, 8.2), window=((7, 7), (11, 11)))
    assert path == [(8, 8)] and distance == 0


def test_actual_sc2_map_window_upper_bounds_are_exclusive():
    current = open_map()
    assert current.find_path(MapType.Ground, (8.1, 8.1), (10.6, 8.6), window=((8, 8), (11, 9)))[0] == []
    assert current.find_path(MapType.Ground, (8.1, 8.1), (10.6, 8.6), window=((7, 7), (13, 11)))[0]


def test_actual_sc2_map_can_snap_a_blocked_endpoint_so_nonempty_path_is_insufficient():
    current = open_map()
    current.create_block((10.5, 8.5), (3, 3))
    path, _ = current.find_path(MapType.Ground, (8.1, 8.1), (10.6, 8.6), window=((7, 7), (15, 13)))
    assert path and path[-1] != (11, 9)


def test_formation_checks_only_a_small_local_window_before_replacing_the_action():
    micro, tank, command, _ = setup(island=False)
    current = micro.pather.map
    calls = []

    def query(*args, **kwargs):
        calls.append(kwargs.get("window"))
        return current.find_path(*args, **kwargs)

    micro.pather.map = NS(height_map=current.height_map, find_path=query)
    result = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    assert result.position != command.position
    assert len(calls) == 1 and calls[0] is not None
    low, high = calls[0]
    assert 0 < high[0] - low[0] <= 7 and 0 < high[1] - low[1] <= 7


def test_existing_shot_does_not_query_formation_pathing():
    enemy = soldier(2, position=(10, 5))
    micro, tank, command, _ = setup(island=False, enemies=[enemy])
    micro.pather.map = NS(find_path=lambda *args, **kwargs: pytest.fail("shot must bypass role pathing"))
    result = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    assert result.is_attack and result.target is enemy


def test_a_single_cell_zero_distance_query_can_still_allow_a_small_adjustment():
    micro, tank, _, _ = setup(island=False)
    micro.group.units[1].position = Point2((3.5, 5.5))
    micro.rules.formation_context["goal"] = (20, 20)
    command = Action(Point2((20, 20)), True)
    result = micro.rules.solve_unit_action(micro, tank, command, micro.unit_solve_combat)
    path, distance = micro.pather.map.find_path(MapType.Ground, tuple(tank.position), tuple(result.position),
                                                window=((4, 4), (8, 8)))
    assert result.position != command.position and path == [(5, 5)] and distance == 0


@pytest.mark.parametrize("position,ally,goal", [
    ((.6, 8.2), (1.6, 12.2), (20, 10.2)),
    ((31.4, 8.2), (30.4, 12.2), (10, 10.2)),
])
def test_local_query_window_is_clipped_to_grid_bounds(position, ally, goal):
    micro, own, _, _ = setup(kind=U.MARINE, island=False)
    own.position = Point2(position)
    micro.group.units[1].position = Point2(ally)
    micro.rules.formation_context["goal"] = goal
    grid = np.ones((32, 32), dtype=np.uint8)
    pathfinder = PathFinder(grid)
    windows = []

    def query(_kind, start, end, **kwargs):
        window = kwargs.get("window")
        windows.append(window)
        return pathfinder.find_path(tuple(start), tuple(end), window=window)

    micro.pather.map = NS(height_map=grid, find_path=query)
    micro.ai.in_pathing_grid = lambda point: 0 <= point.x < 32 and 0 <= point.y < 32
    result = micro.rules.solve_unit_action(micro, own, Action(Point2(goal), True), micro.unit_solve_combat)
    assert result.position != Point2(goal) and len(windows) == 1
    low, high = windows[0]
    assert 0 <= low[0] < high[0] <= 32 and 0 <= low[1] < high[1] <= 32
