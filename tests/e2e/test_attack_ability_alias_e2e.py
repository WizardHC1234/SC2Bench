"""Actual platform dispatch must honor client-specific attack ability aliases."""
import os
import json

import pytest

from tests.e2e.test_base_abilities_e2e import _home, _install, _wait
from tests.helpers.drive import drive

pytestmark = pytest.mark.skipif(
    os.environ.get("SC2BENCH_E2E", "").strip() not in {"1", "true", "yes"},
    reason="Set SC2BENCH_E2E=1 to run real StarCraft II tests",
)


@pytest.mark.parametrize("defend_first", [False, True], ids=["fresh_attack", "defend_then_attack"])
def test_battlecruiser_dispatch_actually_moves(monkeypatch, tmp_path, defend_first):
    from sc2.ids.ability_id import AbilityId as A
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.bot import BenchBot

    state = {"spawned": False, "positions": {}, "offers": {}, "attack_accepted": 0, "attack_rejected": 0}
    original_do = BenchBot.do

    def observed_do(ai, action, *args, **kwargs):
        result = original_do(ai, action, *args, **kwargs)
        if action.unit.type_id == U.BATTLECRUISER and action.ability in {A.ATTACK, A.ATTACK_ATTACK}:
            key = "attack_accepted" if result else "attack_rejected"
            state[key] += 1
        return result

    monkeypatch.setattr(BenchBot, "do", observed_do)

    async def collect(act):
        if not state["spawned"]:
            await act.ai.client.debug_create_unit([[U.BATTLECRUISER, 3, _home(act), act.ai.player_id]])
            state["spawned"] = True
        for unit in act.ai.units(U.BATTLECRUISER):
            state["positions"][unit.tag] = unit.position
            state["offers"][unit.tag] = [a.name for a in act.cd_manager.available_dict.get(unit.tag, [])]

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race="terran", enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=120))
        for _ in range(8):
            obs, _, done, _ = drive(env, [_wait(1)])
            assert not done
            if obs.own_forces.free.get("battlecruiser", 0) >= 3:
                break
        assert obs.own_forces.free.get("battlecruiser", 0) == 3, state
        before = dict(state["positions"])
        obs, feedback, done, _ = drive(env, [
            {"name": "dispatch_group", "arguments": {"source": "group_0", "units": {"battlecruiser": 3},
                                                       "order": "defend" if defend_first else "attack",
                                                       "target": "zone_1" if defend_first else "zone_4"}},
            _wait(10),
        ])
        assert not done and feedback.receipts[0].result == "accepted", feedback
        if defend_first:
            # The nearby defend station can be only a few tiles from the rally.
            assert max(state["positions"][tag].distance_to(pos) for tag, pos in before.items()) > 1, state
            before = dict(state["positions"])
            group = next(key for key in obs.combat if key != "group_0")
            obs, feedback, done, _ = drive(env, [
                {"name": "attack_group", "arguments": {"group": group, "target": "zone_4"}},
                _wait(10),
            ])
            assert not done and feedback.receipts[0].result == "accepted", feedback
        moved = [state["positions"][tag].distance_to(pos) for tag, pos in before.items()]
        (tmp_path / "movement_evidence.json").write_text(json.dumps({
            "defend_first": defend_first, "attack_travel_seconds": 10,
            "distances_moved": moved, "attack_commands_accepted": state["attack_accepted"],
            "attack_commands_rejected": state["attack_rejected"], "available_abilities": state["offers"],
        }, indent=2), encoding="utf-8")
        assert min(moved) > 10, {"moved": moved, "state": state, "combat": obs.combat}
        assert state["attack_accepted"] > 0 and state["attack_rejected"] == 0, state
    finally:
        env.close()


@pytest.mark.parametrize("race,unit_name", [("terran", "marine"), ("protoss", "stalker"), ("zerg", "hydralisk")])
def test_ordinary_attack_orders_still_move_all_races(monkeypatch, tmp_path, race, unit_name):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    kind = getattr(U, unit_name.upper())
    state = {"spawned": False, "positions": {}}

    async def collect(act):
        if not state["spawned"]:
            await act.ai.client.debug_create_unit([[kind, 3, _home(act), act.ai.player_id]])
            state["spawned"] = True
        for unit in act.ai.units(kind):
            state["positions"][unit.tag] = unit.position

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=120))
        for _ in range(8):
            obs, _, done, _ = drive(env, [_wait(1)])
            assert not done
            if obs.own_forces.free.get(unit_name, 0) >= 3:
                break
        assert obs.own_forces.free.get(unit_name, 0) == 3, obs.own_forces
        before = dict(state["positions"])
        obs, feedback, done, _ = drive(env, [
            {"name": "dispatch_group", "arguments": {"source": "group_0", "units": {unit_name: 3},
                                                       "order": "attack", "target": "zone_4"}},
            _wait(10),
        ])
        assert not done and feedback.receipts[0].result == "accepted", feedback
        moved = [state["positions"][tag].distance_to(pos) for tag, pos in before.items()]
        (tmp_path / "movement_evidence.json").write_text(json.dumps({
            "race": race, "unit": unit_name, "attack_travel_seconds": 10, "distances_moved": moved,
        }, indent=2), encoding="utf-8")
        assert min(moved) > 10, {"race": race, "moved": moved, "combat": obs.combat}
    finally:
        env.close()
