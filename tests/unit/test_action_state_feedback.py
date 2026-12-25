"""Immediate command state must reflect staging, not simulated execution."""
import pytest

from sc2bench_env import Environment, EpisodeConfig, ToolCall
from sc2bench_env.adapters.llm import LLMAdapter


def call(turn, name, **args):
    return turn.call(ToolCall(name, args))


@pytest.mark.parametrize("race,unit", [("terran", "marine"), ("protoss", "stalker"), ("zerg", "roach")])
def test_same_composition_dispatch_uses_new_units_and_respects_available_stock(tmp_path, race, unit):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race))
        env.backend.units[unit] = 4
        args = dict(source="group_0", order="attack", target="zone_3", units={unit: 2})
        turn = env.begin_tool_turn()
        assert call(turn, "dispatch_group", **args).status == "staged"
        commit(env, turn)
        turn = env.begin_tool_turn()
        result = call(turn, "dispatch_group", **args)
        assert result.status == "staged"
        assert result.data["effect"]["group"] == "group_2"
        assert call(turn, "dispatch_group", **args).status == "rejected"
        obs, *_ = commit(env, turn)
        assert obs.combat["group_2"]["alive"] == {unit: 2}
        assert not obs.own_forces.free
    finally:
        env.close()


def commit(env, turn):
    call(turn, "advance", seconds=1)
    return env.step(turn.finish())


@pytest.mark.parametrize("race,unit,key,label", [
    ("terran", "viking", "outside_pool", "Outside the home pool"),
    ("zerg", "roach", "home_defense", "Assigned to automatic defense outside groups"),
    ("protoss", "stalker", "in_production_units", "In production"),
])
def test_failed_dispatch_reports_only_confirmed_source_counts(monkeypatch, race, unit, key, label):
    env = Environment("fake", record_trajectory=False)
    try:
        env.reset(EpisodeConfig(race=race))
        snapshot = env.backend.snapshot()
        snapshot.info[key] = {unit: 1}
        if key != "in_production_units":
            snapshot.units[unit] = 1
            snapshot.info["unavailable_army"] = {unit: 1}
        monkeypatch.setattr(env.backend, "snapshot", lambda: snapshot)
        tool = ToolCall("dispatch_group", dict(source="group_0", order="defend",
                                               target="zone_1", units={unit: 1}))
        result = env.begin_tool_turn().call(tool)
        text = LLMAdapter().render_tool_result(tool, result)
        assert result.status == "rejected" and label in text
        assert ("automatic defense" in text) == (key == "home_defense")
        assert "Execution: not staged" in text
    finally:
        env.close()


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_queue_includes_prior_staged_work_and_cancel_without_advancing(tmp_path, race, worker):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race))
        turn = env.begin_tool_turn()
        call(turn, "train", target=worker, count=3)
        result = call(turn, "train", target=worker, count=2)
        rows = result.data["production_tasks"]
        assert sum(r["remaining"] for r in rows) == 5
        assert all(r["submission"] == "staged" for r in rows)
        cancelled = call(turn, "cancel", target_action="train", target=worker, count=2)
        assert sum(r["remaining"] for r in cancelled.data["production_tasks"]) == 3
        assert env.task_manager.active_demands() == []
        assert env.backend.snapshot().game_time_seconds == 0
        text = LLMAdapter(race=race).render_tool_result(ToolCall("train", {"target": worker, "count": 2}), result)
        assert f"Status: staged | train {worker} x2" in text
        assert "Living: 12 | In production: 0 | Unstarted: 3 -> 5" in text
        assert f"1. train {worker} x3 | Staged | Cancellable: 3" in text
        assert f"2. train {worker} x2 | Staged (+2) | Cancellable: 2" in text
        cancel_text = LLMAdapter(race=race).render_tool_result(ToolCall("cancel", {}), cancelled)
        assert f"cancel train {worker}" in cancel_text
        assert "Unstarted: 5 -> 3 (removed 2)" in cancel_text
        assert "returns no resources" in cancel_text
        assert f"1. train {worker} x3 | Staged" in cancel_text and "(+" not in cancel_text
    finally:
        env.close()


@pytest.mark.parametrize("race,worker,ability,verb", [
    ("terran", "scv", "call_mule", "build"),
    ("terran", "scv", "scan", "research"),
    ("terran", "scv", "supply_drop", "train"),
    ("protoss", "probe", "chrono_boost", "research"),
    ("zerg", "drone", "inject_larva", "train"),
    ("zerg", "drone", "spawn_creep_tumor", "build"),
])
def test_cancel_ability_reports_actual_staging_and_preserves_orders(race, worker, ability, verb):
    env = Environment("fake", record_trajectory=False)
    try:
        env.reset(EpisodeConfig(race=race))
        turn = env.begin_tool_turn()
        adapter = LLMAdapter(race=race)
        cancel = ToolCall("cancel", {"target_action": verb, "target": ability})
        before = turn.call(cancel)
        assert before.status == "no_op"
        assert "No such request is staged" in adapter.render_tool_result(cancel, before)

        assert call(turn, "train", target=worker, count=2).status == "staged"
        assert call(turn, ability, **({"target": "zone_1"} if ability == "scan" else {})).status == "staged"
        after = turn.call(cancel)
        assert after.status == "no_op"
        assert after.data["effect"]["removed_unstarted"] == 0
        text = adapter.render_tool_result(cancel, after)
        assert f"{ability} is an ability" in text and "request remains staged" in text
        assert "Unstarted: 0 -> 0" not in text
        assert f"1. train {worker} x2" in text
        call(turn, "advance", seconds=5)
        assert [a.action for a in turn.finish().actions] == ["train", ability]
    finally:
        env.close()


def test_validation_rejection_preserves_current_staged_queue(tmp_path):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset()
        turn = env.begin_tool_turn()
        call(turn, "build", target="supply_depot")
        result = call(turn, "train", target="marine", count=-1)
        assert result.status == "rejected"
        assert [(r["target"], r["remaining"]) for r in result.data["production_tasks"]] == [("supply_depot", 1)]
        text = LLMAdapter().render_tool_result(ToolCall("train", {}), result)
        assert "Status: rejected" in text and "Reason:" in text
        assert "1. build supply_depot x1 | Staged" in text and "(+" not in text
        assert env.task_manager.active_demands() == []
    finally:
        env.close()


def test_previous_paid_work_is_not_reported_as_newly_staged(tmp_path):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset()
        turn = env.begin_tool_turn()
        call(turn, "train", target="scv", count=1)
        commit(env, turn)
        turn = env.begin_tool_turn()
        result = call(turn, "build", target="supply_depot")
        old = next(r for r in result.data["production_tasks"] if r["target"] == "scv")
        new = next(r for r in result.data["production_tasks"] if r["target"] == "supply_depot")
        assert old["submission"] == "committed" and old["in_production"] == 1
        assert new["submission"] == "staged"
        text = LLMAdapter().render_tool_result(ToolCall("build", {"target": "supply_depot"}), result)
        assert "1. train scv x1 | In production: 1" in text
        assert "2. build supply_depot x1 | Staged (+1)" in text
        assert "Training: scv 1" not in text
    finally:
        env.close()


def test_cancel_removes_only_the_blocked_remainder_and_keeps_frozen_query_distinct(tmp_path):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset()
        turn = env.begin_tool_turn()
        call(turn, "train", target="scv", count=3)
        commit(env, turn)
        turn = env.begin_tool_turn()
        call(turn, "build", target="supply_depot")
        call(turn, "train", target="scv", count=2)
        result = call(turn, "cancel", target_action="train", target="scv", count=4)
        text = LLMAdapter().render_tool_result(ToolCall("cancel", {}), result)
        assert "Unstarted: 4 -> 0 (removed 4)" in text
        assert "Retained (not cancellable): 1" in text
        assert "1. train scv x1 | In production: 1\n2. build supply_depot x1 | Staged" in text
        assert "Blocked:" not in text
        query = call(turn, "query_production_state")
        frozen = LLMAdapter().render_tool_result(ToolCall("query_production_state", {}), query)
        assert "Queue at decision start, before staged changes" in frozen
        assert "1. train scv x3 | In production: 1 | Unstarted: 2" in frozen
    finally:
        env.close()


def test_mixed_production_receipt_preserves_blockers_and_unmatched_observations():
    from sc2bench_env.interface.tools import ToolResult

    result = ToolResult("staged", {
        "action": "train", "request": {"target": "marine", "count": 4},
        "effect": {"added": 4, "unfinished_before": 2, "unfinished_after": 6},
        "production_tasks": [
            {"action": "train", "target": "marine", "remaining": 2, "submission": "committed",
             "in_production": 1, "waiting_to_produce": 1, "waiting_for": "producer_busy",
             "cancellable_count": 1},
            {"action": "build", "target": "factory", "remaining": 1, "submission": "committed",
             "state": "waiting_to_start", "waiting_for": "vespene"},
            {"action": "train", "target": "marine", "remaining": 4, "submission": "staged"},
        ],
        "production_in_progress": {"construction": {}, "training": {"marine": 2}, "research": ["stimpack"]},
    })
    text = LLMAdapter().render_tool_result(ToolCall("train", result.data["request"]), result)
    assert "Unfinished: 2 -> 6" in text
    assert "1. train marine x2 | In production: 1 | Unstarted: 1 | Cancellable: 1 | Blocked: all compatible production lanes are currently occupied" in text
    assert "2. build factory x1 | Unstarted: 1 | Blocked: gas budget" in text
    assert "3. train marine x4 | Staged (+4)" in text
    assert "Training: marine 2" in text and "Research: stimpack" in text
    assert "Construction:" not in text


@pytest.mark.parametrize("race,unit", [("terran", "marine"), ("protoss", "zealot"), ("zerg", "zergling")])
def test_dispatch_split_and_reinforcement_preserve_home_counts(tmp_path, race, unit):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race))
        env.backend.units[unit] = 20
        turn = env.begin_tool_turn()
        first = call(turn, "dispatch_group", source="group_0", order="attack", target="zone_3", units={unit: 10})
        assert first.data["combat_state"]["home_available"] == {unit: 10}
        second = call(turn, "dispatch_group", source="group_1", order="defend", target="zone_2", units={unit: 3})
        state = second.data["combat_state"]
        assert state["home_available"] == {unit: 10}
        rows = {r["group"]: r for r in state["after"]}
        assert rows["group_1"]["allocated_units"] == {unit: 7}
        assert rows["group_2"]["allocated_units"] == {unit: 3}
        assert rows["group_2"]["observed_units"] == {}
        third = call(turn, "reinforce_group", source="group_0", destination="group_1", units={unit: 2})
        assert third.data["combat_state"]["home_available"] == {unit: 8}
        assert third.data["effect"]["available_after_staging"] == {unit: 8}
        text = LLMAdapter(race=race).render_tool_result(ToolCall("reinforce_group", {}), third)
        assert "group_0 -> group_1" in text and f"Units: {unit} 2" in text
        assert "Current: none" in text and f"Planned: {unit} 9" in text
        assert "group_2" not in text
        assert f"Home available after staging: {unit} 8" in text
        assert env.task_manager.active_demands() == []
        assert env.backend.snapshot().game_time_seconds == 0
    finally:
        env.close()


def test_preview_starts_from_observed_hold_until_new_order_is_staged(tmp_path):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset()
        env.backend.units["marine"] = 10
        turn = env.begin_tool_turn()
        call(turn, "dispatch_group", source="group_0", order="attack", target="zone_3", units={"marine": 6})
        commit(env, turn)
        env._last_observation["combat"]["group_1"].update(style="defend", phase="holding_after_attack")
        turn = env.begin_tool_turn()
        changed = call(turn, "attack_group", group="group_1", target="zone_5")
        assert changed.data["combat_state"]["before"][0]["order"] == "defend"
        assert changed.data["combat_state"]["after"][0]["order"] == "attack"
        extra = call(turn, "reinforce_group", source="group_0", destination="group_1", units={"marine": 2})
        assert extra.data["combat_state"]["after"][0]["order"] == "attack"
    finally:
        env.close()


def test_order_change_rejection_merge_and_retreat_remain_pending(tmp_path):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset()
        env.backend.units["marine"] = 20
        turn = env.begin_tool_turn()
        call(turn, "dispatch_group", source="group_0", order="attack", target="zone_3", units={"marine": 6})
        call(turn, "dispatch_group", source="group_0", order="defend", target="zone_2", units={"marine": 4})
        commit(env, turn)
        turn = env.begin_tool_turn()
        changed = call(turn, "attack_group", group="group_1", target="zone_5")
        assert changed.data["combat_state"]["before"][0]["target"] == "zone_3"
        assert changed.data["combat_state"]["after"][0]["target"] == "zone_5"
        rejected = call(turn, "reinforce_group", source="group_0", destination="group_1", units={"marine": 50})
        assert rejected.status == "rejected" and rejected.data["effect"]["missing"] == {"marine": 40}
        assert rejected.data["combat_state"]["home_available"] == {"marine": 10}
        assert rejected.data["combat_state"]["after"][0]["target"] == "zone_5"
        merged = call(turn, "merge_groups", destination="group_1", sources=["group_2"])
        rows = {r["group"]: r for r in merged.data["combat_state"]["after"]}
        assert rows["group_1"]["pending_merge_sources"] == ["group_2"]
        assert rows["group_1"]["allocated_units"] == {"marine": 6}
        assert rows["group_2"]["merge_pending_into"] == "group_1"
        turn.abort()
        turn = env.begin_tool_turn()
        result = call(turn, "retreat_group", group="group_1")
        row = result.data["combat_state"]["after"][0]
        assert row["order"] == "retreat" and row["method"] == "move"
        assert row["target"] == "zone_0"
        assert result.data["combat_state"]["home_available"] == {"marine": 10}
        text = LLMAdapter().render_tool_result(ToolCall("retreat_group", {"group": "group_1"}), result)
        assert "arrival pending" in text
    finally:
        env.close()


def test_malformed_group_arguments_still_return_rejection(tmp_path):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset()
        turn = env.begin_tool_turn()
        result = call(turn, "merge_groups", destination=["bad"], sources=[{}])
        assert result.status == "rejected"
        assert result.data["combat_state"]["before"] == result.data["combat_state"]["after"] == []
    finally:
        env.close()


def test_casualties_are_not_counted_as_available_reinforcements(tmp_path):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset()
        env.backend.units["marine"] = 20
        turn = env.begin_tool_turn()
        call(turn, "dispatch_group", source="group_0", order="attack", target="zone_3", units={"marine": 10})
        commit(env, turn)
        group = next(d for d in env.task_manager.active_demands() if d.group == "group_1")
        # Simulate six casualties in the backend's observed membership.
        work = next(w for w in env.backend._queue if w.demand_id == group.demand_id)
        work.alive_units = {"marine": 4}
        env.backend.units["marine"] = 14
        turn = env.begin_tool_turn()
        result = call(turn, "reinforce_group", source="group_0", destination="group_1", units={"marine": 2})
        row = result.data["combat_state"]["after"][0]
        assert row["observed_units"] == {"marine": 4}
        assert row["allocated_units"] == {"marine": 6}
        assert result.data["combat_state"]["home_available"] == {"marine": 8}
    finally:
        env.close()


def test_noop_and_empty_cancel_queue_are_explicit(tmp_path):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset()
        turn = env.begin_tool_turn()
        call(turn, "research", target="stimpack")
        duplicate = call(turn, "research", target="stimpack")
        assert duplicate.status == "no_op" and len(duplicate.data["production_tasks"]) == 1
        cancelled = call(turn, "cancel", target_action="research", target="stimpack")
        assert cancelled.data["production_tasks"] == []
        text = LLMAdapter().render_tool_result(ToolCall("cancel", {"target_action": "research", "target": "stimpack"}), cancelled)
        assert "Production queue (execution order):\nnone" in text
    finally:
        env.close()


def test_started_building_remains_visible_after_its_request_completes(tmp_path):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset()
        env.backend.minerals = 500
        turn = env.begin_tool_turn()
        call(turn, "build", target="supply_depot")
        call(turn, "advance", seconds=5)
        env.step(turn.finish())
        turn = env.begin_tool_turn()
        result = call(turn, "train", target="scv", count=1)
        assert not any(r["target"] == "supply_depot" for r in result.data["production_tasks"])
        assert result.data["production_in_progress"]["construction"]["supply_depot"] == 1
        assert "Construction: supply_depot 1" in LLMAdapter().render_tool_result(ToolCall("train", {}), result)
    finally:
        env.close()


@pytest.mark.parametrize("race,townhall", [
    ("terran", "command_center"), ("protoss", "nexus"), ("zerg", "hatchery"),
])
def test_staged_response_does_not_promise_construction_after_advance(race, townhall):
    env = Environment("fake", record_trajectory=False)
    try:
        env.reset(EpisodeConfig(race=race))
        env.backend.minerals = 0
        turn = env.begin_tool_turn()
        result = call(turn, "build", target=townhall)
        text = LLMAdapter(race=race).render_tool_result(ToolCall("build", {}), result)
        assert result.status == "staged" and "Execution: awaiting advance" in text
        assert "begins after advance" not in text
        observation, _, _, _ = commit(env, turn)
        work = next(row for row in observation.production_priority if row["target"] == townhall)
        assert work["waiting_for"] == "resources"
        assert observation.building[townhall]["under_construction"] == 0
    finally:
        env.close()


def test_native_work_preserves_unknowns_and_filters_inactive_research(monkeypatch):
    env = Environment("fake", record_trajectory=False)
    try:
        env.reset()
        snapshot = env.backend.snapshot()
        snapshot.info.update({
            "under_construction": None,
            "in_production_units": None,
            "in_progress_research": {"stimpack": 1, "combat_shield": 0},
        })
        monkeypatch.setattr(env.backend, "snapshot", lambda: snapshot)
        turn = env.begin_tool_turn()
        result = call(turn, "build", target="supply_depot")
        assert result.data["production_in_progress"] == {
            "construction": None, "training": None, "research": ["stimpack"],
        }
        text = LLMAdapter().render_tool_result(ToolCall("build", {}), result)
        assert "- Construction: unknown" in text
        assert "- Training: unknown" in text
        assert "- Research: stimpack" in text
        assert "combat_shield" not in text
    finally:
        env.close()


@pytest.mark.parametrize("race,unit", [("terran", "marine"), ("protoss", "stalker"), ("zerg", "roach")])
def test_targeted_withdrawal_preview_reports_loan_and_destination(tmp_path, race, unit):
    env = Environment("fake", record_dir=tmp_path)
    try:
        env.reset(EpisodeConfig(race=race))
        env.backend.units[unit] = 4
        turn = env.begin_tool_turn()
        call(turn, "dispatch_group", source="group_0", order="attack", target="zone_3", units={unit: 4})
        commit(env, turn)
        env._last_observation["combat"]["group_1"]["auto_defense_units"] = {unit: 3}
        turn = env.begin_tool_turn()
        args = dict(group="group_1", target="zone_2")
        result = call(turn, "retreat_group", **args)
        assert result.status == "staged"
        row = result.data["combat_state"]["after"][0]
        assert row["target"] == "zone_2" and row["auto_defense_units"] == {unit: 3}
        text = LLMAdapter().render_tool_result(ToolCall("retreat_group", args), result)
        assert "automatic defense at decision start" in text and "hold position" in text
    finally:
        env.close()
