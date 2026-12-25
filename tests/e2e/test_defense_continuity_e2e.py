"""Replay-derived defense situations run against the actual SC2 pathing grid."""
import os

import pytest
from sc2.ids.unit_typeid import UnitTypeId as U
from sc2.position import Point2

from sc2bench_env import Environment, EpisodeConfig
from tests.e2e.test_base_abilities_e2e import _install, _wait
from tests.helpers.drive import drive

pytestmark = pytest.mark.skipif(os.environ.get("SC2BENCH_E2E") != "1", reason="Requires SC2")


def _game():
    return EpisodeConfig(race="terran", enemy_race="terran", opponent="veryeasy",
                         map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=45)


def test_defend_order_crosses_sealed_natural(monkeypatch, tmp_path):
    """Rush 1. Recreate the six deployed footprints, including the depot-side bottleneck."""
    from sc2bench_env.backends.sharpy.gather import PlanHomeGather

    state = {}
    tanks = {U.SIEGETANK, U.SIEGETANKSIEGED}
    parked = [(40.69, 107.83), (41.78, 109.70), (39.00, 108.23),
              (40.69, 111.48), (41.94, 112.86), (43.20, 114.64)]

    def point(ai, x, y):
        if ai.start_location.x > ai.game_info.map_center.x:
            return Point2((ai.game_info.map_size.x - x, ai.game_info.map_size.y - y))
        return Point2((x, y))

    def rally(gather):
        return point(gather.ai, 41, 111) if state.get("go") else point(gather.ai, 32.7, 108.5)

    async def collect(act):
        ai = act.ai
        natural, third = act.zone_manager.expansion_zones[1:3]
        if not state:
            state["bases"] = True
            await ai.client.debug_create_unit([[U.COMMANDCENTER, 1, z.center_location, 1] for z in (natural, third)])
        elif natural.is_ours and third.is_ours:
            if "spawn" not in state:
                state["spawn"] = True
                await ai.client.debug_create_unit([[U.SIEGETANK, 1, point(ai, x, y), 1]
                                                   for x, y in [(32.6, 107.8), (33.9, 109.0)]])
            elif state.get("go") and "movers" not in state:
                state["movers"] = ai.units.of_type(tanks).tags
                state["start"] = ai.time
                await ai.client.debug_create_unit([[U.SIEGETANKSIEGED, 1, point(ai, x, y), 1] for x, y in parked])
            elif "movers" in state:
                guards = ai.units.of_type(tanks).tags_not_in(state["movers"])
                state["min_sieged"] = min(state.get("min_sieged", 6), len(guards(U.SIEGETANKSIEGED)))
                state["restored"] = len(guards(U.SIEGETANKSIEGED).closer_than(6, rally(ai.bench_home_gather)))
                arrived = ai.units(U.SIEGETANKSIEGED).tags_in(state["movers"]).closer_than(5, point(ai, 39.5, 92.5))
                if len(arrived) == 2:
                    state.setdefault("arrival", ai.time - state["start"])

    monkeypatch.setattr(PlanHomeGather, "home_point", rally)
    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(_game())
        for _ in range(7):
            if obs.own_forces.free.get("siege_tank", 0) >= 2:
                break
            obs, *_ = drive(env, [_wait(1)])
        state["go"] = True
        order = {"source": "group_0", "units": {"siege_tank": 2}, "order": "defend", "target": "zone_2"}
        _, feedback, _, _ = drive(env, [{"name": "dispatch_group", "arguments": order}, _wait(1)])
        assert feedback.receipts[0].result == "accepted"
        for _ in range(6):
            _, _, done, _ = drive(env, [_wait(5)])
            assert not done
        print(state)
        assert state.get("arrival", 60) < 30, state
        assert state["min_sieged"] >= 5 and state["restored"] == 6, state
    finally:
        env.close()


def test_auto_defense_keeps_firing_across_short_gaps(monkeypatch, tmp_path):
    """Brief gaps in ground contact during an ongoing raid with air support."""
    state = {"shots": 0, "packs": 0, "last": {}}

    async def collect(act):
        ai = act.ai
        home = ai.start_location
        if "start" not in state:
            state["start"] = ai.time
            await ai.client.debug_control_enemy()
            await ai.client.debug_create_unit([
                [U.SIEGETANKSIEGED, 5, home.offset((0, -5)), 1],
                [U.MARAUDER, 5, home.offset((8, -2)), 2],
                [U.VIKINGFIGHTER, 2, home.offset((0, -6)), 2],
            ])
            return
        ground = ai.enemy_units(U.MARAUDER).visible
        for enemy in ai.enemy_units.of_type({U.MARAUDER, U.VIKINGFIGHTER}).visible:
            enemy.hold_position()
        phase = (ai.time - state["start"]) % 2.68
        if ground and phase >= 1.45:
            await ai.client.debug_kill_unit(list(ground.tags))
        elif not ground and phase < .6:
            await ai.client.debug_create_unit([[U.MARAUDER, 5, home.offset((8, -2)), 2]])
        for unit in ai.units.of_type({U.SIEGETANK, U.SIEGETANKSIEGED}):
            last, cooldown = state["last"].get(unit.tag, (None, 0))
            state["packs"] += unit.type_id == U.SIEGETANK and last == U.SIEGETANKSIEGED
            state["shots"] += unit.type_id == U.SIEGETANKSIEGED and unit.weapon_cooldown > cooldown
            state["last"][unit.tag] = unit.type_id, unit.weapon_cooldown

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        env.reset(_game())
        for _ in range(5):
            _, _, done, _ = drive(env, [_wait(4)])
            assert not done
        print(state)
        assert state["packs"] < 5 and state["shots"] > 10, state
    finally:
        env.close()
