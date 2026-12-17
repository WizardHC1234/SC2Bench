"""Ground worker routes use actual vision and only observed hazards."""
import asyncio
from types import SimpleNamespace as NS
from unittest.mock import AsyncMock

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2
from sharpy.managers.core.roles import UnitTask
from sc2bench_env.backends.sharpy.zones import ZoneRegistry
from tests.unit.test_scout_all import scout_act


def setup_scout(kind=U.SCV, route=("zone_2",)):
    act, worker = scout_act(route)
    worker.type_id = kind
    worker.health, worker.shield = 20, 20 if kind == U.PROBE else 0
    worker.sight_range, worker.radius = 8, 0.4
    ai = act.ai
    ai.time = 0
    ai.all_enemy_units = []
    ai.game_info = NS(playable_area=NS(x=-50, y=-50, width=100, height=100))
    ai.in_pathing_grid = lambda p: True
    ai.get_terrain_height = lambda p: 0
    ai.is_visible = lambda p: False
    ai.zone_registry.center_for = lambda name: (10 * int(name.split("_")[1]), 0)
    ai.client = NS(query_pathings=AsyncMock(side_effect=lambda pairs: [
        unit.distance_to(point) for unit, point in pairs]))
    return act, worker


def enemy(x, **attrs):
    data = dict(type_id=U.MARINE, is_visible=True, is_ready=True, can_attack_ground=True,
                ground_range=5, radius=0.4, position=Point2((x, 0)), is_attacking=False)
    return NS(**{**data, **attrs})


@pytest.mark.parametrize("kind", [U.SCV, U.PROBE, U.DRONE])
def test_actual_vision_required_and_worker_released(kind):
    act, worker = setup_scout(kind)
    assert not asyncio.run(act.execute())
    point = worker.move.call_args.args[0]
    assert point.distance_to(Point2((20, 0))) == pytest.approx(7)
    worker.position = Point2((15, 0))
    assert not asyncio.run(act.execute()) and act._index == 0
    assert act.ai.client.query_pathings.await_count == 1
    act.ai.is_visible = lambda p: True
    assert asyncio.run(act.execute()) and act._done
    assert act.roles.unit_role(worker) == UnitTask.Idle
    assert worker.move.call_args.args[0] == act.ai.start_location


def test_inaccessible_approach_is_not_claimed_as_a_visit():
    act, worker = setup_scout()
    act.ai.client.query_pathings.side_effect = lambda pairs: [0] * len(pairs)
    assert asyncio.run(act.execute()) and not act._done
    assert act.ai.client.query_pathings.await_count == 2
    assert act.failure_reason == "scout_path_blocked near zone_0 en route to zone_2"


def test_detour_then_withdraw_if_no_safe_step():
    act, worker = setup_scout()
    act.ai.all_enemy_units = [enemy(9)]
    assert not asyncio.run(act.execute())
    assert abs(worker.move.call_args.args[0].y) > 1
    act.ai.all_enemy_units = [enemy(4)]
    assert asyncio.run(act.execute()) and not act._done
    assert act.failure_reason == "scout_withdrew near zone_0 en route to zone_2"
    assert act.roles.unit_role(worker) == UnitTask.Idle
    assert worker.move.call_args.args[0] == act.ai.start_location


def test_memory_and_passive_workers_do_not_trigger_retreat_but_damage_does():
    act, worker = setup_scout(U.PROBE)
    act.ai.all_enemy_units = [enemy(3, is_memory=True), enemy(3, is_snapshot=True),
                              enemy(3, type_id=U.SCV), enemy(3, can_attack_ground=False)]
    assert not asyncio.run(act.execute())
    assert worker.move.call_args.args[0].x > 10
    worker.shield -= 1
    assert asyncio.run(act.execute()) and act.failure_reason.startswith("scout_withdrew")


def test_terrain_distance_only_changes_automatic_order():
    registry = ZoneRegistry()
    registry.sync_from_centers([(0, 0), (10, 0), (20, 0), (30, 0)])
    registry._topology_paths[("zone_0", "zone_1")] = (55, [])
    assert registry.ground_distance((10, 0), (0, 0)) == 55
    for route, first in [("all", "zone_2"), (["zone_1", "zone_2"], "zone_1")]:
        act, _ = setup_scout(route=route)
        act.ai.zone_registry.ground_distance = registry.ground_distance
        assert not asyncio.run(act.execute())
        assert act.current_zone == first


@pytest.mark.parametrize("reason, outcome", [
    (None, "Scout route completed"),
    ("scout_withdrew near zone_1 en route to zone_2", "Scout withdrew near zone_1 en route to zone_2"),
    ("scout_path_blocked near zone_1 en route to zone_2", "Scout path blocked near zone_1 en route to zone_2"),
    ("scout_died", "Scout died en route to zone_2"),
])
def test_scout_terminal_feedback_preserves_route_and_original_event(reason, outcome):
    from sc2bench_env.backends.sharpy.bot import BenchBot
    from sc2bench_env.interface.observation_text import event_lines
    from sc2bench_env.runtime.task import Demand
    from sc2bench_env.runtime.task_manager import TaskManager
    from tests.unit.test_race_backend_tasks import ability_backend

    backend = ability_backend("scout", peak=int(reason is None), failure=reason)
    act, _ = setup_scout(route=["zone_1", "zone_2"])
    act._index = 1 if reason else 2
    act.current_zone = "zone_2" if reason else None
    bot = NS(_macro_tasks=[{"task_id": "test", "action": "scout", "_act": act}])
    backend._bridge.snapshot.info["scout_progress"] = BenchBot._collect_scout_progress(bot)
    demand = Demand(action="scout", target="scv", demand_id="test", route="all")
    manager = TaskManager(demands={"test": demand})
    manager.apply_updates(backend.collect_updates(), game_time=100)
    event = manager.recent_events[-1]
    assert event["type"] == ("demand_failed" if reason else "scout")
    assert event.get("reason") == reason
    text = event_lines([event])[0]
    assert outcome in text and "Zone centers observed:" in text
    assert ("1/2 (zone_1)" if reason else "2/2 (zone_1, zone_2)") in text
