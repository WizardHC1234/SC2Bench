"""Exercise planning-session repetition guards without a game or a model."""
import json

import pytest

from agents.react_agent.initialization.runtime import AgentRuntime
from agents.react_agent.initialization.stage import InitializationStage
from sc2bench_env.interface.tools import ToolCall, tool_specs
from tests.unit.test_pregame_initialization import linux_snapshot, plan, reply


@pytest.fixture
def stage(tmp_path):
    return InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))


def test_mixed_slots_keep_useful_comparisons_even_with_identical_bounds(stage):
    calc = "calculate_production"
    batch = {"units": {"marine": 48, "scv": 45}, "ready_slots": {"barracks": 2}}
    responses = iter([reply((calc, {**batch, "window_seconds": t}))
                      for t in (300, 400, 500, 600, 700, 800)] +
                     [reply(("query_race_data", {"race": "terran"})),
                      reply((calc, {**batch, "window_seconds": 900}))])
    offered, events = [], []

    def model(messages, tools):
        offered.append({tool["function"]["name"] for tool in tools})
        return next(responses)

    runtime = AgentRuntime(model, verbose=False, max_tool_rounds=8, on_tool=events.append)
    assert runtime.run(stage).status == "tool_round_limit"
    full = set(stage.specs)
    assert offered == [full] * 8
    bounds = [e["result"]["data"]["queue_bounds"] for e in events[:6]]
    assert bounds[0]["barracks"] != bounds[1]["barracks"]
    assert bounds[2]["command_center"]["min_slots"] == 2
    assert bounds[3]["command_center"]["min_slots"] == 1
    assert bounds[3] == bounds[4] == bounds[5]


def test_same_window_bounds_for_different_work_do_not_pause(stage):
    for n, seconds in [(1, 300), (2, 400), (3, 500)]:
        args = {"units": {"marine": n}, "window_seconds": seconds}
        call = ToolCall("calculate_production", args)
        assert stage.call_tool(call).data["queue_bounds"]["barracks"] == {"min_slots": 1}
        assert stage.tools_after([{"name": call.name, "arguments": args}]) == stage.tool_specs


@pytest.mark.parametrize("race,unit,change", [
    ("terran", "marine", False), ("terran", "marine", True),
    ("protoss", "zealot", False), ("zerg", "zergling", False),
])
def test_changed_counts_accepted_after_duplicate_and_cache_is_exact(tmp_path, race, unit, change):
    stage = InitializationStage(tmp_path, linux_snapshot(), race, tool_specs(race))
    calc = "calculate_production"
    responses = iter(reply((calc, {"units": {unit: count}})) for count in (2, 2, 4 if change else 2, 2, 2))
    offered = []

    def model(messages, tools):
        offered.append({t["function"]["name"] for t in tools})
        return next(responses)

    events = []
    runtime = AgentRuntime(model, max_tool_rounds=5, verbose=False, on_tool=events.append)
    assert runtime.run(stage).status == "tool_round_limit"
    full = set(stage.specs)
    recovery = race == "terran" and not change
    assert offered == [full] * 3 + [{"write_file"} if recovery else full, full]
    assert [e["result"]["data"].get("cached", False) for e in events] == [False, True, not change, not recovery, True]
    assert [e["round"] for e in events if e["result"]["status"] != "ok"] == ([4] if recovery else [])
    assert events[2]["result"]["data"]["items"][unit]["count"] == (4 if change else 2)
    assert not (tmp_path / "planning.md").exists()


def test_cached_estimate_uses_latest_valid_draft_without_counting_workers_twice(stage):
    def repeat(units):
        call = ToolCall("calculate_production", {"units": units})
        stage.call_tool(call)
        stage.tools_after([{"name": call.name, "arguments": call.arguments}])
        result = stage.call_tool(call)
        assert result.data["cached"]
        return stage.render_result(call, result)

    def save(text):
        return stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": text}))

    units = {"marine": 60, "marauder": 16, "siege_tank": 8, "medivac": 4}
    assert save(plan()).data["supply_by_row"][-1] == 200
    first = repeat(units)
    assert "124 supply" in first and "184/200" in first
    assert "before writing policy.md" in first
    assert "60 workers + 140 army" in repeat(units)
    assert save(plan().replace("60 workers", "56 workers")).data["supply_by_row"][-1] == 196
    assert "180/200" in repeat(units)
    included = json.loads(repeat({**units, "scv": 56}))
    assert included["data"]["additional_supply"] == 180
    assert "entire final army" not in included["note"]
    assert "validation_issue" in save("unfinished").data
    assert "56 workers" not in repeat(units)


def test_shorter_window_reports_single_job_limit_and_preserves_raw_result(stage):
    args = {"units": {"marine": 10}, "window_seconds": 60}
    calc = "calculate_production"
    stage.call_tool(ToolCall(calc, args))
    stage.tools_after([{"name": calc, "arguments": args}])
    call = ToolCall(calc, {**args, "window_seconds": 1})
    result = stage.call_tool(call)
    visible = json.loads(stage.render_result(call, result))
    assert visible["data"]["queue_bounds"] == result.data["queue_bounds"]
    assert "items" in result.data and "items" not in visible["data"]
    assert f'{result.data["items"]["marine"]["base_seconds_each_job"]:g} seconds' in visible["note"]


def test_after_three_equal_estimates_model_can_edit_then_calculate_again(stage, tmp_path):
    from tests.unit.test_pregame_initialization import POLICY

    calc = "calculate_production"
    first = {"units": {"marine": 60, "marauder": 16, "siege_tank": 8, "medivac": 4}}
    changed = {"units": {**first["units"], "marine": 64}}
    drafts = {"planning.md": plan(), "policy.md": POLICY}
    responses = iter([
        reply(*[("write_file", {"path": path, "content": content}) for path, content in drafts.items()]),
        reply((calc, first)), reply((calc, first)), reply((calc, first)),
        reply(("edit_file", {"path": "planning.md", "old_text": "30 Marines", "new_text": "28 Marines"})),
        reply((calc, changed)),
    ])
    events, offered = [], []

    def model(messages, tools):
        offered.append({t["function"]["name"] for t in tools})
        return next(responses)

    runtime = AgentRuntime(model, max_tool_rounds=6, verbose=False, on_tool=events.append)
    assert runtime.run(stage).status == "tool_round_limit"
    assert offered == [set(stage.specs)] * 4 + [{"edit_file", "write_file", "submit_strategy"}, set(stage.specs)]
    assert all(e["result"]["status"] == "ok" for e in events)
    assert "184/200" in events[3]["model_visible_result"]
    assert events[-2]["result"]["data"]["supply_by_row"][-1] == 198
    assert events[-1]["result"]["data"]["additional_supply"] == 128
    assert not events[-1]["result"]["data"].get("cached")
    assert (tmp_path / "planning.md").read_text(encoding="utf8") == plan().replace("30 Marines", "28 Marines")
    assert (tmp_path / "policy.md").read_text(encoding="utf8") == POLICY


def test_alternating_drafts_keep_all_tools_and_preserve_history(stage, tmp_path):
    first = plan().replace("30 Marines", "28 Marines")

    def edit(old, new):
        return reply(("edit_file", {"path": "planning.md", "old_text": f"{old} Marines",
                                    "new_text": f"{new} Marines"}))

    responses = iter([reply(("write_file", {"path": "planning.md", "content": first})),
                      edit(28, 32), edit(32, 28), edit(28, 32),
                      reply(("read_file", {"path": "planning.md"})), edit(32, 30)])
    offered, events = [], []

    def model(messages, tools):
        offered.append({tool["function"]["name"] for tool in tools})
        return next(responses)

    runtime = AgentRuntime(model, verbose=False, max_tool_rounds=6, on_tool=events.append)
    assert runtime.run(stage).status == "tool_round_limit"
    full = set(stage.specs)
    assert offered == [full] * 6
    assert "alternated" not in events[3]["model_visible_result"]
    assert "validation_issue" in events[3]["result"]["data"]
    assert [m["content"] for m in runtime.messages if m["role"] == "tool"] == [
        e["model_visible_result"] for e in events]
    assert "validation_issue" not in events[-1]["result"]["data"]
    assert (tmp_path / "planning.md").read_text(encoding="utf-8") == plan()


def test_repeated_drafts_keep_validation_feedback_and_all_tools(stage):
    for count in (28, 28, 32, 32, 30):
        content = plan().replace("30 Marines", f"{count} Marines")
        receipt = stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": content}))
        assert receipt.status == "ok"
        assert ("validation_issue" in receipt.data) == (count > 30)
        if count < 30:
            assert receipt.data["notes"]
            assert "Review the flagged milestones" in receipt.data["next_step"]
        assert stage.tools_after([{"name": "write_file"}]) == stage.tool_specs


def test_duplicate_receipt_keeps_other_issues_and_does_not_change_the_file(stage, tmp_path):
    content = plan("137 Marines, 1 Banshee, 1 Marine").replace("21 Supply Depots", "15 Supply Depots")
    call = ToolCall("write_file", {"path": "planning.md", "content": content})
    receipt = stage.call_tool(call)
    issue = receipt.data["validation_issue"]
    assert "Duplicate 'marine' entries (137 and 1)" in issue
    assert "201/200 supply" in issue and "Capacity: 165/200" in issue
    assert "starport_techlab for banshee" in issue and "short 35 capacity" in issue
    assert stage._final_supply is None
    assert (tmp_path / "planning.md").read_text("utf8") == content


def test_duplicate_at_intermediate_checkpoint_has_no_full_supply_goal(stage):
    row = "| Mid | 8:00 | 40 workers, 2 bases, 2 gas | 8 Supply Depots | 20 Marines, 1 Marine |"
    draft = plan().replace("| Full |", row + "\n| Full |")
    receipt = stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": draft}))
    issue = receipt.data["validation_issue"]
    assert "Mid: 40 workers + 21 army = 61 supply, capacity 94" in issue
    assert "below target" not in issue and "Full: Capacity:" in issue


def test_repeated_duplicate_offers_one_rewrite_then_restores_all_tools(stage):
    drafts = [plan("30 Marines, 1 Tank, " + unit) for unit in ("1 Marine", "1 Siege Tank", "1 Tank")]
    responses = iter([reply(("write_file", {"path": "planning.md", "content": text}))
                      for text in (*drafts, plan(), drafts[0])])
    offered, events = [], []

    def model(messages, tools):
        offered.append({t["function"]["name"] for t in tools})
        return next(responses)

    runtime = AgentRuntime(model, max_tool_rounds=5, verbose=False, on_tool=events.append)
    assert runtime.run(stage).status == "tool_round_limit"
    assert offered == [set(stage.specs)] * 3 + [{"write_file"}, set(stage.specs)]
    assert [i for i, e in enumerate(events) if "review_row" in e["result"]["data"]] == [2]
    assert json.loads(events[2]["model_visible_result"])["data"]["review_row"] in drafts[-1]
    assert "validation_issue" not in events[3]["result"]["data"]


def test_advisory_only_does_not_force_rewrite(stage):
    content = plan().replace("21 Supply Depots", "15 Supply Depots")
    call = ToolCall("write_file", {"path": "planning.md", "content": content})
    for _ in range(3):
        receipt = stage.call_tool(call)
        assert stage.tools_after([call.to_dict()]) == stage.tool_specs
    feedback = json.loads(stage.render_result(call, receipt))["data"]
    assert feedback["review_row"] in content
    assert "capacity" in feedback["next_step"]


@pytest.mark.parametrize("production", ["15 Supply Depots", "1 unknown_structure"])
def test_repeated_overflow_takes_priority_over_capacity_and_invalid_production(stage, production):
    draft = plan("141 Marines").replace("21 Supply Depots", production)
    draft = draft.replace("12 workers, 1 base, 0 gas", "16 workers, 1 base, 0 gas")
    call = ToolCall("write_file", {"path": "planning.md", "content": draft})
    for _ in range(3):
        receipt = stage.call_tool(call)
        offered = stage.tools_after([call.to_dict()])
    assert "201/200" in receipt.data["validation_issue"]
    assert "141 Marines" in receipt.data["review_row"]
    assert "supply limit" in receipt.data["next_step"]
    assert [s.name for s in offered] == ["write_file"]
    wrong_file = ToolCall("write_file", {"path": "policy.md", "content": "wrong file"})
    assert stage.call_tool(wrong_file).status == "rejected"
    assert not stage.files.path("policy.md").exists()
    assert stage.tools_after([wrong_file.to_dict()], paused={"edit_file"}) == stage.tool_specs
    assert stage.call_tool(wrong_file).status == "ok"
