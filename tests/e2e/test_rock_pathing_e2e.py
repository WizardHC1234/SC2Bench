"""Native pathing regressions for the ground and influence grids."""
import numpy as np
import pytest

from sc2bench_env import Environment, EpisodeConfig
from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


@pytest.mark.parametrize("race,kind,key", [
    ("terran", "MARAUDER", "marauder"),
    ("protoss", "STALKER", "stalker"),
    ("zerg", "ROACH", "roach"),
])
def test_withdraw_around_intact_rock(monkeypatch, tmp_path, race, kind, key):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.position import Point2
    from sc2bench_env.backends.sharpy.acts import ActCombatMission
    from sharpy.managers.core.roles import UnitTask

    # Replay fixture: a lone Stalker alternated between two blocked waypoints.
    start = Point2((99.26, 42.53))
    mission = ActCombatMission("defend", "zone_0", {key: 1})
    spawned = False
    arrival = []

    async def collect(act):
        nonlocal spawned
        ai = act.ai
        if not spawned:
            spawned = True
            await ai.client.debug_create_unit([[getattr(U, kind), 1, start, ai.player_id]])
            await mission.start(act.knowledge)
            mission.phase = "withdrawing"
        troops = ai.units(getattr(U, kind))
        if troops and not mission.end_reason:
            if not mission._bound:
                mission._tags = list(troops.tags)
                mission._bound = True
                mission._reserved_tags().update(troops.tags)
            act.roles.set_tasks(UnitTask.Reserved, troops)
            if mission._run_withdraw(troops):
                arrival.append((ai.time, troops.first.position))

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race, enemy_race="protoss", opponent="veryeasy",
                                map_name="AcropolisLE", seed=1, game_time_limit_seconds=90))
        for _ in range(5):
            drive(env, [_wait(10)])
            if mission.end_reason:
                break
        assert mission.end_reason == "withdrawn" and arrival, (mission.end_reason, arrival)
        assert arrival[0][1].distance_to(start) > 65, arrival
    finally:
        env.close()


@pytest.mark.parametrize("map_name", ["AcropolisLE", "KairosJunctionLE"])
def test_destroyed_rocks_reopen_native_ground(monkeypatch, tmp_path, map_name):
    snapshots = []
    centers = []

    async def collect(act):
        ai = act.ai
        rocks = [u for u in ai.destructables if u.name.startswith("Destructible")
                 and u.name.endswith(("Huge", "BLUR", "ULBR", "4x4", "6x6"))]
        if not snapshots:
            await ai.client.debug_show_map()
            snapshots.append(None)
        elif len(snapshots) == 1 and rocks and all(ai.is_visible(u.position) for u in rocks):
            centers.extend(u.position for u in rocks)
            snapshots.append(grids(act))
            await ai.client.debug_kill_unit([u.tag for u in rocks])
        elif len(snapshots) == 2 and not rocks:
            snapshots.append(grids(act))

    def grids(act):
        return (act.ai.game_info.pathing_grid.data_numpy.T > 0,
                np.asarray(act.pather.path_finder_terrain.map) > 0,
                np.asarray(act.pather.map.map.ground_pathing) > 0)

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race="protoss", enemy_race="protoss", opponent="veryeasy",
                                map_name=map_name, seed=1, game_time_limit_seconds=25))
        drive(env, [_wait(6)])
        assert len(snapshots) == 3 and centers
        for x, y in centers:
            area = np.s_[int(x)-7:int(x)+7, int(y)-7:int(y)+7]
            opened = [(after & ~before)[area] for before, after in zip(snapshots[1], snapshots[2])]
            assert opened[0].any()
            for actual in opened[1:]:
                np.testing.assert_array_equal(actual, opened[0], err_msg=str((map_name, x, y)))
    finally:
        env.close()
