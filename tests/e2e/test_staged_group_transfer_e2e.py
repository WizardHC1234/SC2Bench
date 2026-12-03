"""Native tool-turn transactions must split newly staged groups without losing units."""
from __future__ import annotations

import json
import os

import pytest

from tests.e2e.test_base_abilities_e2e import _home, _install, _wait
from tests.helpers.drive import drive
from tests.helpers.obs_invariants import assert_obs_consistent


pytestmark = pytest.mark.skipif(
    os.environ.get("SC2BENCH_E2E", "").strip() not in {"1", "true", "yes"},
    reason="Set SC2BENCH_E2E=1 to run real StarCraft II tests",
)


@pytest.mark.parametrize("case", ["partial", "full", "chain"])
def test_newly_staged_transfers_keep_actual_members_and_move(monkeypatch, tmp_path, case):
    from sc2.ids.ability_id import AbilityId as A
    from sc2.ids.unit_typeid import UnitTypeId as U
    from sc2bench_env import Environment, EpisodeConfig
    from sc2bench_env.backends.sharpy.bot import BenchBot
    from sc2bench_env.interface.tools import ToolCall

    state = {"spawned": False, "positions": {}, "home_tags": set(),
             "moving_tags": set(), "accepted_tags": set(), "rejected": [], "errors": []}
    original_do = BenchBot.do

    def observed_do(ai, action, *args, **kwargs):
        result = original_do(ai, action, *args, **kwargs)
        if action.unit.type_id == U.MARINE and action.ability in {A.MOVE, A.ATTACK, A.ATTACK_ATTACK}:
            if result:
                state["accepted_tags"].add(action.unit.tag)
            else:
                state["rejected"].append((action.unit.tag, action.ability.name))
        return result

    monkeypatch.setattr(BenchBot, "do", observed_do)

    async def collect(act):
        if not state["spawned"]:
            await act.ai.client.debug_create_unit([[U.MARINE, 4, _home(act), act.ai.player_id]])
            state["spawned"] = True
        state["home_tags"] = set(getattr(act.ai, "bench_group0_tags", ()))
        for unit in act.ai.units(U.MARINE):
            state["positions"][unit.tag] = unit.position
            if unit.orders:
                state["moving_tags"].add(unit.tag)
        state["errors"].extend((error.ability_id, str(error.result))
                               for error in act.ai.state.action_errors)

    _install(monkeypatch, collect)
    env = Environment("sharpy", record_dir=tmp_path / "records")
    evidence = {"case": case}
    try:
        obs = env.reset(EpisodeConfig(
            race="terran", enemy_race="terran", opponent="veryeasy", seed=1,
            map_name="KairosJunctionLE", blocking_decisions=True, game_time_limit_seconds=120,
        ))
        for _ in range(8):
            obs, _, done, _ = drive(env, [_wait(1)])
            assert not done
            if obs.own_forces.free.get("marine", 0) == 4:
                break
        assert obs.own_forces.free.get("marine", 0) == 4, obs.own_forces
        before = dict(state["positions"])
        original_tags = set(before)
        assert len(original_tags) == 4

        # Actual tool calls share one paused turn; source group_1 has never
        # existed in a native game frame when the second dispatch is staged.
        turn = env.begin_tool_turn()
        results = []

        def dispatch(source, count, target):
            result = turn.call(ToolCall("dispatch_group", {
                "source": source, "units": {"marine": count},
                "order": "attack", "target": target,
            }))
            results.append(result.to_dict())
            assert result.status == "staged", result.to_dict()
            return result.data["effect"]["group"]

        first = dispatch("group_0", 4, "zone_4")
        second = dispatch(first, 4 if case == "full" else 2, "zone_6")
        expected = {first: 0 if case == "full" else 2, second: 4 if case == "full" else 2}
        if case == "chain":
            third = dispatch(second, 1, "zone_8")
            expected.update({second: 1, third: 1})
        assert state["positions"] == before, "Staging must not advance the native simulation"
        turn.call(ToolCall("advance", {"seconds": 10}))
        obs, feedback, done, _ = env.step(turn.finish())
        assert not done, obs.game
        assert all(receipt.result == "accepted" for receipt in feedback.receipts), feedback
        assert_obs_consistent(obs)

        def memberships(observation):
            return {group: set(observation.combat.get(group, {}).get("member_tags", ()))
                    for group in expected}

        tags = memberships(obs)
        assert {group: len(members) for group, members in tags.items()} == expected, obs.combat
        all_members = [tag for members in tags.values() for tag in members]
        assert len(all_members) == len(set(all_members)) == 4
        assert set(all_members) == original_tags
        assert not original_tags & state["home_tags"], state
        assert not obs.own_forces.free.get("marine", 0), obs.own_forces
        assert all(demand.end_reason != "force_destroyed"
                   for demand in env.task_manager.demands.values()), env.task_manager.demands
        assert original_tags <= state["accepted_tags"], state
        assert original_tags <= state["moving_tags"], state
        moved = {tag: state["positions"][tag].distance_to(point) for tag, point in before.items()}
        assert min(moved.values()) > 10, {"moved": moved, "combat": obs.combat}

        # Exercise another native transaction after transfer acknowledgement.
        # No source may rebind its old stock and no destination may hang.
        obs, _, done, _ = drive(env, [_wait(2)])
        assert not done
        assert memberships(obs) == tags, obs.combat
        assert not original_tags & state["home_tags"]
        assert not state["errors"], state["errors"]
        evidence.update({
            "staged_calls": results, "expected_counts": expected,
            "native_members": {group: sorted(members) for group, members in tags.items()},
            "native_home_tags": sorted(original_tags & state["home_tags"]),
            "distance_moved_in_ten_seconds": moved,
            "accepted_command_tags": sorted(state["accepted_tags"]),
            "rejected_commands": state["rejected"], "native_action_errors": state["errors"],
        })
    finally:
        evidence["record_directory"] = str(env.record_path)
        (tmp_path / "staged_transfer_evidence.json").write_text(
            json.dumps(evidence, indent=2), encoding="utf-8",
        )
        env.close()
