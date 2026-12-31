"""Cross-file validation at the initialization tool boundary."""
import json

import pytest

from agents.react_agent import benchmark_runtime
from agents.react_agent.initialization.alignment import check_opening
from agents.react_agent.initialization.files import digest
from agents.react_agent.initialization.milestones import Milestone
from agents.react_agent.initialization.runtime import AgentRuntime
from agents.react_agent.initialization.shared import prepare_run_policy
from agents.react_agent.initialization.stage import InitializationFailed, InitializationStage
from agents.react_agent.initialization.submission import check_milestone_supply
from sc2bench_env.catalog.knowledge import game_data
from sc2bench_env.interface.tools import ToolCall, tool_specs
from tests.unit.test_pregame_initialization import POLICY, linux_snapshot, plan, reply


_ROW = ("| Mid | 8:00 | 40 SCVs, 2 bases, 2 gas structures | 8 Supply Depots, "
        "3 Barracks (1 Reactor, 1 Tech Lab), 2 Factories (1 Tech Lab), 1 Starport | "
        "20 Marines, 6 Marauders, 4 Siege Tanks, 2 Medivacs |\n")
_PLAN = plan().replace("| Full |", _ROW + "| Full |")
_GOOD = "8:00 — 40 SCVs, 2 bases, 2 Refineries, 2 Factories, 4 Siege Tanks. Start 1 more Factory."
_BAD = "8:00 — 52 SCVs, 3 bases, 4 gas structures. Attack with the army."
_FIRST = "By 8:00 — Train Marines while expanding. If threatened, defend the natural."
_LAST = "By 14:00 — Finish the army and maintain reinforcements."


def _orders(*steps):
    start, end = "**Opening and Build Order**", "**Production Priorities**"
    body = "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1))
    return POLICY.partition(start)[0] + start + "\n\n" + body + "\n\n" + end + POLICY.partition(end)[2]


def _policy(step):
    return _orders(step, _LAST)


def _review(policy):
    with game_data(linux_snapshot()):
        return check_milestone_supply(_PLAN, "terran", policy=policy)


def _write(stage, path, content):
    return stage.call_tool(ToolCall("write_file", {"path": path, "content": content})).data


@pytest.fixture
def stage(tmp_path):
    return InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))


def test_duplicate_roster_receipt_identifies_both_counts_without_summing(stage):
    draft = _PLAN.replace("4 Siege Tanks, 2 Medivacs", "4 Siege Tanks, 2 Medivacs, 1 tank")
    issue = _write(stage, "planning.md", draft)["validation_issue"]
    assert "Duplicate 'siege_tank' entries (4 and 1)" in issue
    assert "remove the extra entry" in issue
    assert "validation_issue" not in _write(stage, "planning.md", _PLAN)


def test_saved_strategy_prompts_review_without_changing_the_plan(stage, tmp_path):
    draft = _policy(_FIRST).replace("Commit with reinforcements ready", "Attack once Stimpack is ready")
    assert "Write the milestone table" in _write(stage, "policy.md", draft)["next_step"]
    feedback = _write(stage, "planning.md", _PLAN)
    assert "before submitting" in feedback["next_step"]
    assert feedback["review"]["planning.md"] == _PLAN
    assert "Attack once Stimpack is ready" in feedback["review"]["policy.md"]
    assert feedback["review"]["policy.md"] == draft
    call = ToolCall("edit_file", {"path": "policy.md", "old_text": "Stimpack is ready",
                                  "new_text": "Stimpack and Combat Shield are ready"})
    result = stage.call_tool(call)
    rendered = json.loads(stage.render_result(call, result))["data"]
    assert rendered["supply"] == 200 and "validation_issue" not in rendered
    assert "planning.md" in rendered["next_step"] and "review" not in rendered
    assert (tmp_path / "planning.md").read_text(encoding="utf-8") == _PLAN
    assert stage.submission.accepted is None
    invalid = _write(stage, "policy.md", _policy(_BAD))
    assert "workers 52 vs 40" in str(invalid["notes"]) and "validation_issue" not in invalid


def test_terran_plan_receipt_aligns_costs_and_supply_with_their_milestones(stage):
    call = ToolCall("write_file", {"path": "planning.md", "content": _PLAN})
    receipt = stage.call_tool(call)
    visible = json.loads(stage.render_result(call, receipt))["data"]
    rows = visible["milestones"].splitlines()
    assert rows[1] == "0:00 | 12 | 0 | 12/15 | -"
    assert rows[2].startswith("8:00 | 40 | 48 | 88/94 | ")
    assert rows[3].startswith("14:00 | 60 | 140 | 200/200 | ")
    for row, cost in zip(rows[2:], receipt.data["interval_costs"]):
        assert row.endswith(f"{cost['minerals']}/{cost['gas']}")
    assert "supply_by_row" not in visible and "interval_costs" not in visible
    assert receipt.data["supply_by_row"] == [12, 88, 200]
    assert receipt.data["army_supply_by_row"] == [0, 48, 140]


def test_model_can_revise_the_roster_after_review_without_rewriting_the_build_order(stage):
    goal = "30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors"
    short = "40 Marines, 12 Marauders, 6 Siege Tanks, 6 Medivacs"
    draft = _orders("When the first Barracks finishes, train Marines.").replace(goal, short)
    draft = draft.replace("60 workers", "40 workers").replace("At 200 supply", "Target roster")
    table = _PLAN.replace(goal, short).replace("60 workers", "40 workers")
    _write(stage, "planning.md", table)
    feedback = _write(stage, "policy.md", draft)
    assert feedback["review"] == {"planning.md": table, "policy.md": draft}
    assert sum("66 below target" in note for note in feedback["notes"]) == 1
    assert "supply goal" in feedback["next_step"]
    assert "units and research" in feedback["next_step"]
    assert stage.tools_after([{"name": "write_file"}]) == stage.tool_specs
    edit = ToolCall("edit_file", {"path": "planning.md", "old_text": short,
                                 "new_text": short.replace("40 Marines", "106 Marines")})
    result = stage.call_tool(edit)
    visible = json.loads(stage.render_result(edit, result))["data"]
    assert "14:00 | 40 | 160 | 200/200" in visible["milestones"]
    assert "review" not in visible and "old_text" not in visible and "new_text" not in visible
    assert "unit counts differ" in str(visible["notes"])
    updated = draft.replace("40 Marines", "106 Marines")
    assert _write(stage, "policy.md", updated)["supply"] == 200
    submitted = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert submitted.status == "ok" and submitted.data["sha256"] == digest(updated)


def test_model_owns_opening_counts_and_research(stage, tmp_path):
    plan_text = _PLAN.replace("2 Factories (1 Tech Lab)", "2 Factories (1 Tech Lab), Stimpack")
    plan_text = plan_text.replace("1 Armory |", "1 Armory, Stimpack |")
    receipt = _write(stage, "planning.md", plan_text)
    assert "opening_targets" not in receipt
    assert "policy.md" in receipt["next_step"]
    draft = _policy(_FIRST)
    assert _write(stage, "policy.md", draft)["supply"] == 200
    path = tmp_path / "policy.md"
    assert path.read_text(encoding="utf-8") == draft
    submit = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert submit.status == "ok" and "opening_from_plan" not in submit.data["checks"]
    assert path.read_text(encoding="utf-8") == draft
    assert digest(draft) == submit.data["sha256"]


@pytest.mark.parametrize("steps", [
    (_FIRST.replace("8:00", "7:55"), _LAST),
    (_FIRST.replace("8:00", "~8:00"), _LAST),
    (_LAST,),
    (_FIRST,),
    (_FIRST, _FIRST),
    (_LAST, _FIRST),
    (_FIRST, _LAST, _LAST),
    ("By 8:00 — Start weapons research at 6:30.", _LAST),
    ("Build a Barracks while training SCVs.", "Expand when the route is safe."),
])
def test_build_order_can_group_milestones_without_exact_timestamps(stage, tmp_path, steps):
    _write(stage, "planning.md", _PLAN)
    draft = _orders(*steps)
    assert _write(stage, "policy.md", draft)["review"]["policy.md"] == draft
    submitted = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert submitted.status == "ok" and stage.submission.accepted
    assert (tmp_path / "policy.md").read_text(encoding="utf-8") == draft


def test_both_write_orders_submit_and_reload(stage, tmp_path):
    submit = ToolCall("submit_strategy", {"path": "policy.md"})
    _write(stage, "planning.md", _PLAN)
    issue = str(_write(stage, "policy.md", _policy(_BAD))["notes"])
    for text in ("policy.md line", "8:00", "workers 52 vs 40", "bases 3 vs 2", "gas structures 4 vs 2"):
        assert text in issue
    assert (tmp_path / "policy.md").read_text(encoding="utf-8") == _policy(_BAD)
    assert _write(stage, "policy.md", _policy(_GOOD))["supply"] == 200
    changed = _PLAN.replace("40 SCVs", "41 SCVs")
    assert "workers 40 vs 41" in str(_write(stage, "planning.md", changed)["notes"])
    # A fresh submission must check disk even if there was a prior good preview.
    _write(stage, "planning.md", _PLAN)
    (tmp_path / "planning.md").write_text(changed, encoding="utf-8")
    result = stage.call_tool(submit)
    assert result.status == "ok" and result.data["planning_sha256"] == digest(changed)
    assert "workers 40 vs 41" in str(result.data["notes"])
    assert result.data["compared_opening_fields"] == {
        "8:00": ["workers", "bases", "gas structures", "factory", "siege_tank"]}


@pytest.mark.parametrize("step", [
    "8:00 — Build 1 Command Center and 2 more Factories.",
    "8:00 — If the enemy attacks, train 4 Marines.",
    "8:00 — 50 workers, 3 bases if the opponent is passive.",
    "When 50 SCVs are ready, expand to 3 bases.",
    "~8:00 — 50 workers, 3 bases.",
    "8:00–9:00 — 50 workers, 3 bases.",
    "At 8:00, send 8 Marines to the enemy natural.",
    "8:00 — 10 Marines in production, 2 tanks queued.",
    "8:00 — 4 Marines and 3 Tanks in production.",
    "8:00 — 6 Marines, 2 Siege Tanks to defend the natural.",
    "8:00 — 2 Siege Tanks and 8 Marines for the attack.",
    "8:00 — 40 SCVs, 1 Marine, 1 Medivac on patrol.",
    "8:00 — 18 SCVs and 3 Marines at the natural.",
    "8:00 — 40 SCVs, 2 bases, 100 gas.",
])
def test_actions_conditional_and_approximate_goals_are_not_snapshots(step):
    receipt = _review(_policy(step) + "\n- 8:00 — 4 Marines. Defend if attacked.")
    compared = receipt["compared_opening_fields"].get("8:00", [])
    assert not {"marine", "siege_tank", "gas structures"} & set(compared)


def test_intermediate_time_and_detection_only_warn(stage):
    policy = _orders("1:30 — Build 1 Command Center at the natural expansion.",
                     "2:30 — 2 bases, 3 refineries. Use Vikings for anti-air and detection.")
    data = _review(policy)
    assert "60s after" in str(data["notes"]) and "Ravens" in str(data["notes"])
    assert "gas structures 3 vs 2" in str(data["notes"])
    _write(stage, "planning.md", _PLAN)
    _write(stage, "policy.md", _policy(_FIRST) + "\n- Use Vikings for anti-air and detection.")
    result = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert result.status == "ok" and "explicit_opening_counts" not in result.data["checks"]
    assert "Ravens" in str(result.data["notes"])


def test_interval_compares_explicit_end_goal_and_uses_start_for_build_time(stage):
    step = ("7:00–8:00 — Build the natural command_center, 1 refinery; "
            "reach 40 workers and 20 Marines, 5 Marauders, 4 siege_tank.")
    _write(stage, "planning.md", _PLAN)
    receipt = _write(stage, "policy.md", _policy(step))
    assert "60s after a start at 7:00" in str(receipt["notes"])
    assert "marauder 5 vs 6" in str(receipt["notes"])
    submitted = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert submitted.status == "ok"
    assert submitted.data["compared_opening_fields"] == {
        "8:00": ["workers", "marine", "marauder", "siege_tank"]}
    revised = step.replace("7:00–8:00 — Build the natural command_center",
                           "6:30–8:00 — Start the natural command_center at about 6:30")
    reviewed = _review(_policy(revised))
    assert "marauder 5 vs 6" in str(reviewed["notes"])
    assert "Command Center build time" not in str(reviewed["notes"])


def test_stage_distinguishes_construction_totals_from_completed_goals():
    row = Milestone(seconds=240, bases=2, gas=2, workers=24, production={"factory": 1}, units={})
    step = ("2:00–4:00 — Reach 24 workers; build 2 refineries at the main and 2 at the natural "
            "(4 gas structures total); reach 2 Factories total.")
    with game_data(linux_snapshot()):
        matched, errors, notes = check_opening(_orders(step), [row])
    assert matched == {"4:00": ["workers", "factory"]}
    assert len(errors) == 1 and "factory 2 vs 1" in errors[0] and "gas structures" not in errors[0]
    assert len(notes) == 1 and "4:00" in notes[0] and "gas structures 4 vs 2" in notes[0]


@pytest.mark.parametrize("step", [
    "7:00–8:00 — If safe, build more refineries (4 gas structures total).",
    "7:00–8:00 — Start 2 refineries (4 gas structures total).",
    "~8:00 — Add 2 refineries (4 gas structures total).",
    "7:00–8:00 — Build 2 refineries (2 gas structures total).",
])
def test_construction_total_needs_an_unqualified_difference(step):
    data = _review(_policy(step))
    assert data["compared_opening_fields"] == {}
    assert "gas structures" not in str(data["notes"])


@pytest.mark.parametrize("step", [
    "7:00–8:00 — 30 Marines, 10 Tanks.",
    "7:00–8:00 — Train 4 Marines. Add 2 Tanks.",
    "7:00–8:00 — If safe, expand; reach 50 workers.",
    "7:00–8:00 — Reach 4 Marines in production.",
    "7:00–8:00 — Reach about 50 workers.",
    "~7:00–8:00 — Reach 50 workers.",
])
def test_interval_skips_orders_and_uncertain_counts(step):
    assert _review(_policy(step))["compared_opening_fields"] == {}


def test_approximate_order_is_allowed_without_claiming_an_exact_match(stage):
    _write(stage, "planning.md", _PLAN)
    steps = ("At ~0:30, build 1 barracks; at ~1:00, build 1 refinery.\n"
             "2. At ~2:00, build a second Command Center at the natural; build 1 refinery at the natural.\n"
             "3. At ~3:30, build 1 factory and 1 armory; add a third barracks with a reactor.\n"
             "4. At ~6:30, add barracks 4 and 5 with reactors.")
    text = _policy(steps) + "\n- If attacked, use Medivac drops."
    checks = _review(text)
    assert checks["compared_opening_fields"] == {} and "manual transport" in str(checks["notes"])
    assert "manual transport" in str(_write(stage, "policy.md", text)["notes"])
    saved = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert saved.status == "ok" and saved.data["compared_opening_fields"] == {}


def test_cumulative_orders_are_advisory_and_exclude_conditional_replacements():
    steps = ("2:30 — Build 1 Barracks Tech Lab, 1 Factory, and a 2nd Refinery at the natural.\n"
             "2. 5:30 — Build 1 more Factory and 1 more Starport.\n"
             "3. 6:30 — 40 SCVs. Add 2 more Factories and 1 more Starport Reactor.\n"
             "4. 7:00 — If attacked, build 1 more Factory.")
    data = _review(_policy(steps))
    assert "build orders add 4, planning.md ends with 3" in str(data["notes"])


def test_same_refinery_total_keeps_cost_one_time_and_exposes_other_errors(stage):
    expected = _write(stage, "planning.md", _PLAN)
    repeated = _PLAN.replace("8 Supply Depots", "2 Refineries, 8 Supply Depots")
    check = _write(stage, "planning.md", repeated)
    assert "validation_issue" not in check
    assert check["interval_costs"] == expected["interval_costs"]
    for count in (0, 3):
        bad = repeated.replace("2 Refineries, 8 Supply", f"{count} Refineries, 2 Supply")
        issue = str(_write(stage, "planning.md", bad)["notes"])
        assert "Economy lists 2 gas structures" in issue and f"{count} Refineries" in issue
        assert "Need 88 supply" in issue


def test_capacity_and_roster_are_independent(stage):
    text = _PLAN.replace("30 Marines", "18 Marines")
    issue = str(_write(stage, "planning.md", text)["notes"])
    assert "Capacity: 200/200" in issue and "Roster: 60 workers + 128 army = 188/200" in issue
    issue = str(_write(stage, "planning.md", text.replace("21 Supply Depots", "18 Supply Depots"))["notes"])
    assert "Capacity: 189/200" in issue and "Roster: 60 workers + 128 army = 188/200" in issue


@pytest.mark.parametrize("replacement,issue", [("5 Siege Tanks", "siege tank 5 vs 4"),
                                                ("5 Tanks", "siege tank 5 vs 4"),
                                                ("3 Barracks (1 Reactor, 1 Tech Lab), 5 Factories", "factory 5 vs 2"),
                                                ("2 Vikings", "viking 2 vs 0"),
                                                ("5 Factories", "factory 5 vs 2")])
def test_units_and_production_totals(stage, replacement, issue):
    _write(stage, "planning.md", _PLAN)
    step = _GOOD.replace("2 Factories, 4 Siege Tanks", replacement)
    assert issue in str(_write(stage, "policy.md", _policy(step))["notes"])


def test_repeated_write_keeps_all_file_tools_available(stage):
    offered, events = [], []
    write = ("write_file", {"path": "policy.md", "content": _policy(_BAD)})
    responses = iter([
        reply(("write_file", {"path": "planning.md", "content": _PLAN})),
        reply(write), reply(write),
        reply(("edit_file", {"path": "policy.md", "old_text": _BAD, "new_text": _GOOD})),
        reply(("submit_strategy", {"path": "policy.md"})),
    ])

    def model(messages, tools):
        offered.append({tool["function"]["name"] for tool in tools})
        return next(responses)

    result = AgentRuntime(model, verbose=False, on_tool=events.append).run(stage)
    assert result.status == "completed"
    full = set(stage.specs)
    assert offered == [full] * 5
    duplicate = events[2]["result"]["data"]
    assert duplicate["unchanged"] and not duplicate["written"]
    assert duplicate["notes"] == events[1]["result"]["data"]["notes"]
    assert "edit_file" not in duplicate["next_step"]


def test_no_forced_edit_during_initialization():
    payload, _ = benchmark_runtime._request_handlers({"direct_http": True})
    tools = [{"type": "function", "function": {"name": "edit_file"}}]
    kwargs = dict(model="deepseek-v4.1-flash", messages=[], tools=tools, temperature=0, thinking=False)
    assert payload(**kwargs)["tool_choice"] == "auto"
    token = benchmark_runtime.API_ROLE.set("initialization")
    try:
        assert payload(**kwargs)["tool_choice"] == "auto"
    finally:
        benchmark_runtime.API_ROLE.reset(token)


@pytest.mark.parametrize("replacement", ["30 Marines", "29 Marines"])
def test_roster_error_allows_replanning_even_on_noop(stage, replacement):
    invalid = _PLAN.replace("30 Marines", "29 Marines")
    feedback = _write(stage, "planning.md", invalid)
    assert "199/200" in str(feedback["notes"])
    assert stage.tools_after([{"name": "write_file"}]) == stage.tool_specs
    result = stage.call_tool(ToolCall("edit_file", {"path": "planning.md", "old_text": "29 Marines",
                                                   "new_text": replacement}))
    assert result.status == "ok"
    assert result.data["supply_by_row"][-1] == (200 if replacement == "30 Marines" else 199)
    assert stage.tools_after([{"name": "edit_file"}]) == stage.tool_specs


def test_repeated_calculation_after_validation_error_preserves_tools(stage):
    offered = []
    calc = ("calculate_production", {"units": {"marine": 4}})
    invalid = _PLAN.replace("40 SCVs", "120 SCVs")
    responses = iter([
        reply(("write_file", {"path": "planning.md", "content": invalid})),
        reply(("calculate_production", {"units": {"marine": 5}})), reply(calc), reply(calc),
        reply(("edit_file", {"path": "planning.md", "old_text": "120 SCVs", "new_text": "40 SCVs"})),
        reply(("write_file", {"path": "policy.md", "content": _policy(_GOOD)})),
        reply(("submit_strategy", {"path": "policy.md"})),
    ])

    def model(messages, tools):
        offered.append({tool["function"]["name"] for tool in tools})
        return next(responses)

    result = AgentRuntime(model, verbose=False).run(stage)
    assert result.status == "completed"
    full = set(stage.specs)
    assert offered == [full] * 7


def test_review_reaches_model_before_submission_and_is_sent_only_once(stage):
    draft = _policy(_FIRST)
    submit = ("submit_strategy", {"path": "policy.md"})
    responses = iter([
        reply(("write_file", {"path": "planning.md", "content": _PLAN}),
              ("write_file", {"path": "policy.md", "content": draft}), submit),
        reply(submit),
    ])
    events = []

    def model(messages, tools):
        if events:
            assert stage.submission.accepted is None
            assert events[-1]["result"]["data"]["error"]["code"] == "not_submitted"
            review = json.loads(messages[-2]["content"])["data"]["review"]
            assert review["planning.md"] == _PLAN
            assert review["policy.md"] == draft
        return next(responses)

    runtime = AgentRuntime(model, verbose=False, on_tool=events.append)
    assert runtime.run(stage).status == "completed"
    assert runtime.model_rounds == 2 and runtime.tool_calls == 3
    assert sum("review" in e["result"]["data"] for e in events) == 1
    assert events[1]["result"]["data"]["review"]["policy.md"] == (stage.files.root / "policy.md").read_text("utf8")


def test_valid_roster_is_visible_even_when_production_is_invalid(stage):
    receipt = _write(stage, "planning.md", _PLAN.replace("14:00", "8:05"))
    assert "cannot finish before" in str(receipt["notes"])
    assert receipt["supply_by_row"][-1] == receipt["supply_cap_by_row"][-1] == 200


def test_unchanged_valid_draft_does_not_restrict_tools(stage):
    _write(stage, "planning.md", _PLAN)
    _write(stage, "policy.md", _policy(_GOOD))
    result = _write(stage, "policy.md", _policy(_GOOD))
    assert result["unchanged"] and result["supply"] == 200
    assert stage.tools_after([{"name": "write_file"}]) == stage.tool_specs


def test_resume_rejects_a_changed_table_without_redrawing(tmp_path):
    root = tmp_path / "initialization"
    (root / "workspace").mkdir(parents=True)
    (root / "workspace/planning.md").write_text("edited", encoding="utf-8")
    (root / "policy.md").write_text(POLICY, encoding="utf-8")
    for name, value in (("config", {"knowledge": {}}), ("summary", {"status": "completed"}),
                        ("submission", {"accepted": True, "sha256": digest(POLICY), "planning_sha256": digest(_PLAN)})):
        (root / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    with pytest.raises(InitializationFailed, match="planning table"):
        prepare_run_policy(tmp_path, [], None, None)
