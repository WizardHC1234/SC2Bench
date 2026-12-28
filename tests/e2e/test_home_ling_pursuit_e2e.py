"""Four unassigned Zerglings defend the main ramp without an army order."""
import pytest

from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


@pytest.mark.parametrize("map_name,spawn,outer,inner", [
    ("AcropolisLE", (137.2, 51.4), (138.3, 55.2), (138.3, 52.2)),
    ("AcropolisLE", (137.2, 51.4), (141, 80), None),
    ("KairosJunctionLE", (114.2, 42.2), (117, 45), (115, 43)),
])
def test_home_zerglings_pursue_then_regroup(monkeypatch, tmp_path, map_name, spawn, outer, inner):
    from sc2bench_env.backends.sharpy.backend import _ensure_runtime_paths
    _ensure_runtime_paths()
    from sc2.ids.ability_id import AbilityId as A
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2.position import Point2
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.gather import HOME_DEFEND_RADIUS

    state = {}

    async def collect(act):
        ai = act.ai
        home = ai.bench_home_gather.home_point()
        if not state:
            state["furthest"] = 0
            await ai.client.debug_control_enemy()
            await ai.client.debug_create_unit([[U.ZERGLING, 4, home.offset((1, -1)), ai.player_id]])
            return
        guards = ai.units(U.ZERGLING)
        if "spawn" not in state:
            if ai.time >= 3 and len(guards.tags & ai.bench_group0_tags) == 4:
                state["spawn"] = True
                await ai.client.debug_create_unit([[U.ZERGLING, 1, Point2(spawn), 3 - ai.player_id]])
            return
        for scout in ai.enemy_units(U.ZERGLING).visible:
            if scout.is_memory:
                continue
            state.setdefault("scout", scout.tag)
            # Shuttle across the foot of the ramp, or keep running out of range.
            first = state.setdefault("contact", ai.state.game_loop)
            outbound = (ai.state.game_loop - first) % 40 < 20
            scout.move(Point2(outer if inner is None or outbound else inner))
            if scout.distance_to(home) > HOME_DEFEND_RADIUS:
                state["escaped"] = True
        if state.get("scout") in ai.state.dead_units:
            state["killed"] = True
        if guards:
            state["furthest"] = max(state["furthest"], guards.furthest_distance_to(home))
        state["stationed"] = len(guards) == 4 and all(
            u.tag in ai.bench_group0_tags and u.distance_to(home) < 3
            and ai.get_terrain_height(u.position) == ai.get_terrain_height(home)
            and u.is_using_ability({A.HOLDPOSITION, A.HOLDPOSITION_HOLD}) for u in guards
        )

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race="zerg", enemy_race="zerg", opponent="veryeasy",
                                map_name=map_name, seed=2, game_time_limit_seconds=30))
        for _ in range(4):
            drive(env, [_wait(5)])
        if inner is None:
            assert state.get("escaped") and not state.get("killed"), state
        else:
            assert state.get("killed"), state
        assert 8 < state["furthest"] <= HOME_DEFEND_RADIUS, state
        assert state["stationed"], state
    finally:
        env.close()
