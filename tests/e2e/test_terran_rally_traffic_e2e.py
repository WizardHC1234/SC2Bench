"""Reproduce a depleted infantry screen followed by waves of new troops."""
import os

import pytest

from sc2bench_env import Environment, ToolCall
from sc2bench_env.interface.config import EpisodeConfig
from tests.e2e.test_base_abilities_e2e import _install

pytestmark = pytest.mark.skipif(os.environ.get("SC2BENCH_E2E") != "1", reason="Requires SC2")


@pytest.mark.parametrize("map_name,seed", [
    ("KairosJunctionLE", 1), ("KairosJunctionLE", 2), ("AcropolisLE", 1),
])
def test_reserves_reach_home_after_infantry_screen_is_lost(monkeypatch, tmp_path, map_name, seed):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env.backends.sharpy.gather import HOME_GATHER_RADIUS

    # (seconds, tanks, marines, marauders). Survivors must let the replacements in.
    waves = iter([(0, 1, 12, 2), (5, 0, 12, 3), (10, 2, 4, 1), (15, 2, 4, 0),
                  (25, 1, 4, 0), (31, 1, 6, 2), (37, 1, 6, 1), (43, 1, 6, 1),
                  (49, 1, 6, 2), (55, 2, 12, 3)])
    wave = next(waves)
    started = None
    expanded = lost_screen = False
    sampled = []

    async def collect(act):
        nonlocal expanded, started, lost_screen, wave
        ai = act.ai
        natural = act.zone_manager.own_natural
        if not expanded:
            await ai.client.debug_create_unit([[U.COMMANDCENTER, 1, natural.center_location, ai.player_id]])
            expanded = True
            return
        if natural.our_townhall is None or not natural.our_townhall.is_ready:
            return
        if started is None:
            started = ai.time
        elapsed = ai.time - started
        if not lost_screen and elapsed > 24:
            await ai.client.debug_kill_unit([u.tag for u in ai.units.of_type({U.MARINE, U.MARAUDER})])
            lost_screen = True
        if wave and elapsed >= wave[0]:
            spawn = ai.start_location.towards(natural.center_location, 5)
            await ai.client.debug_create_unit([
                [kind, n, spawn, ai.player_id]
                for kind, n in zip((U.SIEGETANK, U.MARINE, U.MARAUDER), wave[1:]) if n
            ])
            wave = next(waves, None)
        if elapsed >= 95:
            point = ai.bench_home_gather.home_point()
            army = ai.units.of_type({U.MARINE, U.MARAUDER, U.SIEGETANK, U.SIEGETANKSIEGED})
            sampled.append((len(army), len(army.tags_in(ai.bench_group0_tags)),
                            sum(u.distance_to(point) <= HOME_GATHER_RADIUS for u in army),
                            len(army.of_type({U.SIEGETANKSIEGED}))))

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race="terran", enemy_race="terran", opponent="veryeasy",
                                map_name=map_name, seed=seed, game_time_limit_seconds=110))
        for _ in range(11):
            turn = env.begin_tool_turn()
            turn.call(ToolCall("advance", {"seconds": 10}))
            if env.step(turn.finish())[2]:
                break
        assert sampled
        # Check physical positions independently of group membership.
        total, grouped, near, sieged = sampled[-1]
        assert total == grouped == 61, sampled[-1]
        assert near >= 0.8 * total, sampled[-1]
        assert sieged == 12, sampled[-1]
    finally:
        env.close()
