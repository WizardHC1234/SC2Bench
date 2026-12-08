"""Role pacing follows the original terrain route through a turning exit."""
import math

import numpy as np
import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2, Rect
from sc2pathlib import PathFinder
from sc2pathlib.map import Sc2Map
from sharpy.combat import Action

from sc2bench_env.backends.sharpy.formation import approach_waypoint
from tests.unit.test_tank_role_pathing import setup


def test_local_route_takes_precedence_over_the_enemy_base_direction():
    center = (40, 130)
    waypoint = approach_waypoint(center, center, (120, 27), 2,
                                 route_point=(32, 116))

    assert waypoint is not None
    assert waypoint["point"][0] < center[0]
    assert waypoint["point"][1] < center[1]
    assert math.dist(center, waypoint["point"]) <= 3


@pytest.mark.parametrize("progress", [-5, 0, 4, 7])
def test_shared_route_axis_does_not_reverse_for_front_or_rear_units(progress):
    center, route = (10, 10), (7, 6)
    axis = (-.6, -.8)
    position = tuple(center[i] + axis[i] * progress for i in (0, 1))
    proposed = approach_waypoint(position, center, (30, 0), 2, route_point=route)

    if progress >= 4:
        # Beyond the role slot, including beyond the route point itself:
        # preserve the original action rather than restoring a rear rank.
        assert proposed is None
    else:
        assert proposed is not None
        step = tuple(proposed["point"][i] - position[i] for i in (0, 1))
        assert sum(step[i] * axis[i] for i in (0, 1)) > 0
        assert sum(step[i] * (route[i] - position[i]) for i in (0, 1)) > 0


def test_short_route_point_caps_the_step_and_center_at_route_keeps_original():
    result = approach_waypoint((0, 0), (0, 0), (100, 0), -1.25,
                               route_point=(.75, 0))
    assert result["point"] == (.75, 0)
    assert approach_waypoint((0, 1), (0, 0), (100, 0), 2,
                             route_point=(0, 0)) is None


def test_unit_at_the_side_converges_on_the_route_instead_of_a_parallel_dead_end():
    position, route = (45, 130), (39, 113)
    result = approach_waypoint(position, (39, 129), (120, 27), 2,
                               route_point=route)
    step = tuple(result["point"][i] - position[i] for i in (0, 1))
    toward = tuple(route[i] - position[i] for i in (0, 1))

    assert result["point"][0] < position[0]
    assert step[0] * toward[1] - step[1] * toward[0] == pytest.approx(0)
    assert math.dist(result["point"], route) < math.dist(position, route)
    assert math.dist(result["point"], position) <= min(3, math.dist(position, route))


def turning_exit(kind, mode):
    micro, own, _, _ = setup(kind=kind, position=(20, 24), mode=mode, island=False)
    micro.group.units[1].position = Point2((21, 23))
    grid = np.zeros((32, 32), dtype=np.uint8)
    grid[4:28, 4:28] = 1
    # The east side is connected, but getting below this ledge requires
    # leaving to the west first. A short southeast step remains reachable.
    grid[16:18, 7:28] = 0
    pather = micro.pather
    pather.path_finder_terrain = PathFinder(grid.T)
    pather.map = Sc2Map(grid, grid, grid * 191, Rect((4, 4, 24, 24)))
    micro.ai.in_pathing_grid = lambda point: bool(grid[int(point.y), int(point.x)])
    goal = Point2((26, 8))
    micro.rules.formation_context["goal"] = tuple(goal)
    center = Point2(tuple(sum(member.position[i] for member in micro.group.units) / 2
                          for i in (0, 1)))
    route = pather.find_path(center, goal, 14)
    return micro, own, Action(route, True)


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.MARINE, U.MARAUDER])
@pytest.mark.parametrize("mode", ["roles", "legacy"])
def test_real_unit_action_follows_western_exit_before_the_southeastern_objective(kind, mode):
    micro, own, command = turning_exit(kind, mode)
    assert command.position.x < own.position.x
    assert command.position.y < own.position.y
    goal = micro.rules.formation_context["goal"]
    # The old positive global-axis projection admitted this opposite x turn.
    assert sum((command.position[i] - own.position[i]) * (goal[i] - own.position[i])
               for i in (0, 1)) > 0

    result = micro.rules.solve_unit_action(micro, own, command, micro.unit_solve_combat)

    assert result.is_attack and result.ability is None
    if mode == "legacy":
        assert result.position == command.position
    else:
        assert result.position != command.position  # Roles remain active.
        assert result.position.x < own.position.x
        assert result.position.y < own.position.y
        assert own.distance_to(result.position) <= 3


@pytest.mark.parametrize("progress", [-4, 4])
def test_real_tank_action_keeps_the_same_route_axis_when_relative_rank_changes(progress):
    micro, own, command = turning_exit(U.SIEGETANK, "roles")
    center = Point2((20.5, 23.5))
    length = center.distance_to(command.position)
    axis = tuple((command.position[i] - center[i]) / length for i in (0, 1))
    own.position = Point2(tuple(center[i] + axis[i] * progress for i in (0, 1)))
    micro.group.units[1].position = Point2(tuple(center[i] - axis[i] * progress for i in (0, 1)))
    result = micro.rules.solve_unit_action(micro, own, command, micro.unit_solve_combat)

    if progress > 0:
        assert result.position == command.position
    else:
        assert result.position != command.position
        assert sum((result.position[i] - own.position[i]) * axis[i] for i in (0, 1)) > 0


def test_an_existing_unit_target_attack_is_kept_as_a_combat_action():
    micro, own, command = turning_exit(U.SIEGETANK, "roles")
    # Even an out-of-range chase must not become a guessed terrain waypoint.
    target = micro.group.units[1]
    target.position = Point2((26, 8))
    result = Action(target, True)
    assert micro.rules.solve_unit_action(micro, own, command, lambda *_: result) is result


@pytest.mark.parametrize("kind", [U.SIEGETANK, U.MARINE, U.MARAUDER])
def test_real_action_brings_side_units_toward_the_original_route(kind):
    micro, own, _, _ = setup(kind=kind, position=(20, 24), island=False)
    micro.group.units[1].position = Point2((8, 24))
    goal = Point2((14, 8))
    micro.rules.formation_context["goal"] = tuple(goal)
    route = micro.pather.find_path(Point2((14, 24)), goal, 14)
    command = Action(route, True)
    result = micro.rules.solve_unit_action(micro, own, command, micro.unit_solve_combat)
    step = tuple(result.position[i] - own.position[i] for i in (0, 1))
    toward = tuple(route[i] - own.position[i] for i in (0, 1))

    assert result.position != route
    assert result.position.x < own.position.x
    assert step[0] * toward[1] - step[1] * toward[0] == pytest.approx(0)
    assert result.position.distance_to(route) < own.distance_to(route)
    assert own.distance_to(result.position) <= min(3, own.distance_to(route))
