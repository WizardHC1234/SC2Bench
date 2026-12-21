"""Targeted native reproductions from the three-race mirror review."""
import os
from collections import Counter

import pytest

from sc2bench_env import Environment, EpisodeConfig
from tests.e2e.test_base_abilities_e2e import _install, _wait
from tests.helpers.drive import drive

pytestmark = pytest.mark.skipif(os.environ.get("SC2BENCH_E2E") != "1", reason="Requires SC2")


def test_interceptors_fight_under_carrier_control(monkeypatch, tmp_path):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.unit import Unit

    calls = Counter()
    fired = set()
    original = Unit.__call__

    def trace(unit, ability, *args, **kwargs):
        if unit.type_id == U.INTERCEPTOR:
            calls[ability.name] += 1
        return original(unit, ability, *args, **kwargs)

    monkeypatch.setattr(Unit, "__call__", trace)
    spawned = False

    async def collect(act):
        nonlocal spawned
        ai = act.ai
        if not spawned:
            spawned = True
            await ai.client.debug_all_resources()
            point = ai.bench_home_gather.home_point()
            await ai.client.debug_create_unit([
                [U.CARRIER, 2, point, ai.player_id],
                [U.MARAUDER, 8, point.towards(ai.game_info.map_center, 5), 2],
            ])
        for unit in ai.units(U.INTERCEPTOR):
            if unit.weapon_cooldown > 0:
                fired.add(unit.tag)

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race="protoss", enemy_race="terran", opponent="veryeasy",
                                map_name="AcropolisLE", seed=1, game_time_limit_seconds=90))
        for _ in range(4):
            drive(env, [_wait(5)])
        assert fired, "No interceptor fired during contact"
        assert not calls, (calls, len(fired))
    finally:
        env.close()


@pytest.mark.parametrize("map_name", ["AcropolisLE", "KairosJunctionLE"])
@pytest.mark.parametrize("race,kind,guard", [
    ("terran", "MARINE", "MARAUDER"),
    ("protoss", "STALKER", "ZEALOT"),
    ("zerg", "HYDRALISK", "ROACH"),
])
def test_reinforcement_leaves_crowded_station(monkeypatch, tmp_path, map_name, race, kind, guard):
    from sc2.ids.unit_typeid import UnitTypeId as U

    troop, guards = getattr(U, kind), getattr(U, guard)
    state = {}

    async def collect(act):
        ai = act.ai
        home = ai.bench_home_gather.home_point()
        if not state:
            state["home"] = home
            await ai.client.debug_create_unit([[troop, 4, home, ai.player_id]])
        if state.pop("crowd", False):
            await ai.client.debug_create_unit([[guards, 44, home, ai.player_id]])
        if state.pop("add", False):
            state["original"] = {u.tag for u in ai.units(troop)}
            await ai.client.debug_create_unit([[troop, 1, home, ai.player_id]])
        if "original" in state:
            for u in ai.units(troop):
                if u.tag not in state["original"]:
                    state["distance"] = u.distance_to(state["home"])
            state["station"] = sum(u.distance_to(state["home"]) < 10 for u in ai.units(guards))

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                map_name=map_name, seed=1, game_time_limit_seconds=100))
        obs, *_ = drive(env, [_wait(4)])
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        _, feedback, *_ = drive(env, [{"name": "dispatch_group", "arguments": dict(
            source="group_0", order="attack", target=target, units={kind.lower(): 4})}, _wait(8)])
        assert feedback.receipts[0].result == "accepted", feedback
        state["crowd"] = True
        drive(env, [_wait(7)])
        state["add"] = True
        drive(env, [_wait(3)])
        _, feedback, *_ = drive(env, [{"name": "reinforce_group", "arguments": dict(
            source="group_0", destination="group_1", units={kind.lower(): 1})}, _wait(17)])
        assert feedback.receipts[0].result == "accepted", feedback
        assert state["distance"] > 12, state
        assert state["station"] >= 40, state
    finally:
        env.close()


@pytest.mark.parametrize("race,target,building", [
    ("terran", "supply_depot", "SUPPLYDEPOT"),
    ("protoss", "pylon", "PYLON"),
    ("zerg", "spawning_pool", "SPAWNINGPOOL"),
])
def test_grid_recovery_skips_unreachable_site_then_builds(monkeypatch, tmp_path, race, target, building):
    """Inject one blocked route during recovery. Let SC2 place and build the replacement."""
    from sc2.client import Client
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sharpy.plans.acts.grid_building import GridBuilding

    state = {}
    kind = getattr(U, building)
    check = GridBuilding._worker_site
    query = Client.query_pathing

    async def watch(act):
        if not state:
            await act.ai.client.debug_all_resources()
            state["ready"] = True
        if any(b.type_id in {kind, U.SUPPLYDEPOTLOWERED} and b.is_ready for b in act.ai.structures):
            state["built"] = True

    async def site(act, worker, point):
        if act.unit_type == kind and "first" not in state:
            state["first"] = worker.tag
            act._unreachable_builder = (worker.tag, act.ai.time + 10)
        result = await check(act, worker, point)
        if act.unit_type == kind and result is not None:
            state["replacement"] = (worker.tag, result)
        return result

    async def route(client, start, end):
        if "blocked" not in state and "first" in state and getattr(start, "tag", None) == state["first"]:
            state["blocked"] = end
            return None
        return await query(client, start, end)

    monkeypatch.setattr(GridBuilding, "_worker_site", site)
    monkeypatch.setattr(Client, "query_pathing", route)
    _install(monkeypatch, watch)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                map_name="KairosJunctionLE", seed=2, game_time_limit_seconds=100))
        drive(env, [_wait(2)])
        drive(env, [{"name": "build", "arguments": {"target": target}}, _wait(25)])
        for _ in range(5):
            if state.get("built"):
                break
            drive(env, [_wait(10)])
        assert "blocked" in state and state.get("built"), state
        tag, point = state["replacement"]
        assert tag != state["first"] and point != state["blocked"], state
    finally:
        env.close()
