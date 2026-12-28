"""Verify the retreat receipt against actual unit positions on the SC2 client."""
from __future__ import annotations

import pytest

from tests.e2e.test_base_abilities_e2e import _install, _wait, pytestmark as sc2_required
from tests.helpers.drive import drive

pytestmark = sc2_required


@pytest.mark.parametrize("spread", [False, True])
def test_nexus_recall_arrival(monkeypatch, tmp_path, spread):
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    samples = []
    home = None

    async def collect(act):
        nonlocal home
        ai = act.ai
        if home is None:
            home = ai.start_location
            origin = home.towards(ai.game_info.map_center, 6)
            await ai.client.debug_create_unit([[U.STALKER, 2, origin, ai.player_id]])
            await ai.client.debug_set_unit_value([ai.townhalls.first.tag], 1, 120)
        samples.append({u.tag: u.position for u in ai.units(U.STALKER)})

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race="protoss", enemy_race="protoss", opponent="veryeasy",
                                      map_name="KairosJunctionLE", seed=1, game_time_limit_seconds=120))
        for _ in range(8):
            obs, _, done, _ = drive(env, [_wait(1)])
            assert not done
            if obs.own_forces.free.get("stalker") == 2:
                break
        assert obs.own_forces.free.get("stalker") == 2
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        _, feedback, done, _ = drive(env, [
            {"name": "dispatch_group", "arguments": {"source": "group_0", "units": {"stalker": 1 if spread else 2},
                                                     "order": "attack", "target": target}},
            _wait(10),
        ])
        assert not done and feedback.receipts[0].result == "accepted"
        if spread:
            _, feedback, done, _ = drive(env, [
                {"name": "reinforce_group", "arguments": {"source": "group_0",
                                                         "destination": "group_1",
                                                         "units": {"stalker": 1}}},
                _wait(4),
            ])
            assert not done and feedback.receipts[0].result == "accepted"
        a, b = samples[-1].values()
        assert (a.distance_to(b) > 8 if spread else a.distance_to(b) < 5)
        start = len(samples) - 1
        events = []
        retreat = {"name": "retreat_group", "arguments": {"group": "group_1", "method": "recall"}}
        for i in range(10):
            obs, feedback, done, _ = drive(env, [retreat, _wait(1)] if not i else [_wait(1)])
            assert not done
            events.extend(e for e in feedback.events if e["type"] == "group_recall")
            if events:
                break
        assert len(events) == 1 and events[0]["status"] == "confirmed", (events, obs.combat)
        arrived = {
            tag for tag, pos in samples[start].items()
            if pos.distance_to(home) > 20 and samples[-1][tag].distance_to(home) <= 8
        }
        assert events[0]["arrived"] == len(arrived) == (1 if spread else 2), (events, samples[-1])
    finally:
        env.close()


@pytest.mark.parametrize("map_name,seed", [("KairosJunctionLE", 1), ("AcropolisLE", 2)])
def test_nexus_recall_during_weapon_contact(monkeypatch, tmp_path, map_name, seed):
    """The Nexus must cast while the squad is still firing, then report real arrivals."""
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig

    state = {}

    async def watch(act):
        ai = act.ai
        if not state:
            state["home"] = ai.start_location
            origin = ai.start_location.towards(ai.game_info.map_center, 6)
            await ai.client.debug_create_unit([[U.STALKER, 3, origin, 1]])
            await ai.client.debug_set_unit_value([ai.townhalls.first.tag], 1, 150)
            return
        group = ai.units(U.STALKER)
        if not group:
            return
        state["positions"] = {u.tag: u.position for u in group}
        if "enemy" not in state and group.closest_distance_to(state["home"]) > 30:
            state["enemy"] = ai.time
            spot = group.center.towards(ai.game_info.map_center, 4)
            await ai.client.debug_create_unit([[U.IMMORTAL, 2, spot, 2]])
        state["firing"] = any(u.weapon_cooldown > 0 for u in group)
        if ai.townhalls.first.energy < 130:
            state.setdefault("spent", ai.time)

    _install(monkeypatch, watch)
    env = Environment("sharpy", record_dir=tmp_path)
    try:
        obs = env.reset(EpisodeConfig(race="protoss", enemy_race="protoss", opponent="veryeasy",
                                      map_name=map_name, seed=seed, game_time_limit_seconds=90))
        for _ in range(8):
            if obs.own_forces.free.get("stalker") == 3:
                break
            obs, *_ = drive(env, [_wait(1)])
        target = next(z["zone_id"] for z in obs.zone_state if z["zone_role"] == "enemy_main")
        attack = {"source": "group_0", "units": {"stalker": 3}, "order": "attack", "target": target}
        _, feedback, *_ = drive(env, [{"name": "dispatch_group", "arguments": attack}, _wait(2)])
        assert feedback.receipts[0].result == "accepted"
        for _ in range(22):
            if state.get("firing"):
                break
            drive(env, [_wait(1)])
        assert state.get("firing") and "spent" not in state, state
        away = {tag for tag, pos in state["positions"].items() if pos.distance_to(state["home"]) > 20}
        recall = {"name": "retreat_group", "arguments": {"group": "group_1", "method": "recall"}}
        _, feedback, *_ = drive(env, [recall, _wait(2)])
        assert feedback.receipts[0].result == "accepted"
        assert "spent" in state, state
        events = list(feedback.events)
        for _ in range(6):
            if any(e["type"] == "group_recall" for e in events):
                break
            _, feedback, *_ = drive(env, [_wait(1)])
            events.extend(feedback.events)
        arrived = [tag for tag, pos in state["positions"].items()
                   if tag in away and pos.distance_to(state["home"]) <= 8]
        reports = [e for e in events if e["type"] == "group_recall"]
        assert len(reports) == 1 and reports[0]["status"] == "confirmed", (reports, state)
        assert reports[0]["arrived"] == len(arrived) > 0, (reports, state)
    finally:
        env.close()
