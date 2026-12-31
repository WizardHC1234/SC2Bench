"""Independent planning sessions using real file/query tools and a fake game."""
from copy import deepcopy
import json

import pytest

from agents.react_agent import benchmark_runtime
from agents.react_agent.prompts import PLANNING_GUIDANCE, STRATEGIC_GUIDANCE
from agents.react_agent.initialization import stage as initialization
from agents.react_agent.initialization.runtime import AgentRuntime
from agents.react_agent.initialization.shared import prepare_run_policy, public_openings
from sc2bench_env import Environment
from sc2bench_env.catalog.knowledge import game_data, require_snapshot_match
from sc2bench_env.interface.agent import AgentInput
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.observations import agent_observation_view
from sc2bench_env.interface.tools import ToolCall


POLICY = """# Mobile Pressure

## Overall Strategy
**Game Plan**
- Use a mobile army to pressure exposed expansions.
**Target Composition**
- Economy — 3 bases, 4 gas structures.
- At 200 supply — 60 workers, 30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors.

## Macro Management

**Opening and Build Order**

1. By 14:00 — Build 1 Supply Depot and a Barracks, then train Marines while expanding.

**Production Priorities**

- Maintain worker and army production.
- Add production when income supports it.

## Military Strategy
**Scouting and Adaptation**
- Scout expansions and army movement.
**Combat Plan**
- Commit with reinforcements ready and withdraw from unfavorable engagements.
- Defend earlier against visible pressure.
"""


def plan(units="30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors"):
    return compact_plan(units, opening_only=True) + "\nprivate budget marker\nCheck gas income before adding production.\n"


def legacy_plan(units="30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors"):
    return f"""## Development Milestones

| Milestone | Estimated time | Bases | Workers (minerals / gas) | Gas structures | Production capacity | Units by type | Army / total supply |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Opening | 0:00 | 1 | 12 / 0 | 0 | 1 base | - | 0 / 12 |
| Full | 15:00 | 3 | 42 / 18 | 6 | Active | {units} | 140 / 200 |

private budget marker
Check gas income before adding production.
"""


def reply(*calls, **extra):
    return {"model": "mock", "content": "", "usage": {"prompt_tokens": 120, "completion_tokens": 15},
            "tool_calls": [{"id": "item_" + str(i), "name": name, "arguments": args}
                           for i, (name, args) in enumerate(calls)], **extra}


def _submit_reviewed(messages):
    assert messages[-1]["role"] == "tool"
    review = json.loads(messages[-1]["content"])["data"]["review"]
    assert review == {"planning.md": plan(), "policy.md": POLICY}
    return reply(("submit_strategy", {"path": "policy.md"}))


def _plan_then_submit(messages):
    if messages[-1]["role"] == "tool":
        return _submit_reviewed(messages)
    return reply(("write_file", {"path": "planning.md", "content": plan()}),
                 ("write_file", {"path": "policy.md", "content": POLICY}))


def linux_snapshot():
    return require_snapshot_match(game_version="4.10.0.75689", base_build=75689,
                                  data_version="B89B5D6FA7CBF6452E721311BFBC6CB2")


def request_for(env, observation):
    turn = env.begin_tool_turn()
    return AgentInput(agent_observation_view(observation), None, tuple(env.tool_specs()), turn.call), turn


@pytest.mark.parametrize("race,worker", [("terran", "scv"), ("protoss", "probe"), ("zerg", "drone")])
def test_actual_opening_version_tools_and_session_are_isolated(tmp_path, race, worker):
    env = Environment("fake", record_dir=tmp_path / "game")
    seen = []
    try:
        obs = env.reset(EpisodeConfig(race=race, enemy_race="terran", opponent="veryhard",
                                      enemy_style="air", seed=18731))
        # Deliberate extra attributes must never leak through the public whitelist.
        obs.hidden_config = {"opponent": "veryhard", "enemy_style": "air", "seed": 18731}
        request, turn = request_for(env, obs)

        units = {"terran": "140 Marines", "protoss": "70 Stalkers", "zerg": "4 Zerglings, 46 Ravagers"}
        policy = POLICY.replace("30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors", units[race])
        if race == "terran":
            policy = policy.replace("At 200 supply", "Target roster")

        def call(messages, tools=None):
            seen.append(deepcopy(messages))
            names = {t["function"]["name"] for t in tools}
            assert names == {"query_unit_data", "query_building_data", "query_research_data",
                             "query_prerequisite_path", "query_race_data", "calculate_production", "read_file", "write_file",
                             "edit_file", "submit_strategy"}
            if len(seen) == 1:
                return reply(("query_unit_data", {"race": race, "names": [worker]}), content="stage-only note")
            if race == "terran" and len(seen) == 3:
                return reply(("submit_strategy", {"path": "policy.md"}))
            assert messages[-1]["role"] == "tool" and "Status: ok" in messages[-1]["content"]
            drafts = [("write_file", {"path": "planning.md", "content": compact_plan(units[race], opening_only=True, race=race)}),
                      ("write_file", {"path": "policy.md", "content": policy})]
            if race != "terran":
                drafts.append(("submit_strategy", {"path": "policy.md"}))
            return reply(*drafts)

        directory = tmp_path / "initialization"
        with game_data(linux_snapshot()):
            result = initialization.run_initialization(request, call, directory,
                episode_instance="instance", retry_delay=0, verbose=False, map_name="KairosJunctionLE",
                strategic_guidance=True)
        public = json.loads((directory / "workspace/reference/public_match.json").read_text())
        policy_template = (directory / "workspace/reference/policy_template.md").read_text(encoding="utf-8")
        assert seen[0][1]["content"].count(policy_template) == 1
        assert seen[0][0]["content"].count(PLANNING_GUIDANCE) == 1
        assert STRATEGIC_GUIDANCE not in seen[0][0]["content"]
        assert [line for line in policy_template.splitlines() if line.startswith(("##", "**"))] == [
            "## Overall Strategy", "**Game Plan**", "**Target Composition**",
            "## Macro Management", "**Opening and Build Order**", "**Production Priorities**",
            "## Military Strategy", "**Scouting and Adaptation**", "**Combat Plan**",
        ]
        planning, expected_template = initialization.templates(race)
        assert expected_template == policy_template
        assert ("Economy —" in expected_template) == (race == "terran")
        assert ("Include Supply Depots" in planning) == (race == "terran")
        assert ("manual transport controls" in expected_template.lower()) == (race == "terran")
        assert ("Write only the table" in planning) == (race == "terran")
        assert (directory / "workspace/reference/planning_template.md").read_text(encoding="utf-8") == planning
        assert seen[0][1]["content"].count(planning) == 1
        economy = initialization.ECONOMY_REFERENCE.read_text(encoding="utf-8")
        assert (directory / "workspace/reference/economy.md").read_text(encoding="utf-8") == economy
        assert seen[0][1]["content"].count(economy) == 1
        assert "General strategic considerations" not in seen[0][1]["content"]
        assert "| Milestone | Estimated time | Economy | Production and technology | Units by type |" in planning
        assert "Army / total supply" not in planning
        assert "## Feasibility" not in planning
        assert "calculate_production" in planning
        assert "ready_slots" not in planning and "window_seconds" not in planning
        assert "Workspace references" not in seen[0][1]["content"]
        system, user = [message["content"] for message in seen[0]]
        assert system.startswith(initialization.planning_prompt(race))
        assert system.count(initialization.TERRAN_STRATEGY_REVIEW) == int(race == "terran")
        assert system.count(initialization.TERRAN_FINAL_REVIEW) == int(race == "terran")
        if race == "terran":
            assert system.index("Work back from the forces") < system.index("Develop and verify your plan")
            assert "Choose the key milestones for your strategy." in planning and "critical upgrade" not in planning
            assert "Leave individual order sizes and the timing of each decision" in system
            assert "interval between decisions" not in system
            assert "enemy composition" in policy_template and "replace losses" in policy_template
            assert "costs of new work" in planning and "resources on hand and expected income" in planning
            assert "in parallel" in planning and "facilities and prerequisites are ready" in planning
            assert "first attack independently of the full-supply target" in planning
            assert "Saving the table calculates" in planning
            assert planning.index("Draft planning.md first") < planning.index("calculate_production")
            assert "by time or trigger" in policy_template
            assert "what should be ready" in policy_template and "what to start in parallel" in policy_template
            assert "cumulative targets" in policy_template and "key units" in policy_template
            assert "an attack window and the force you expect to need" in policy_template
            assert "forces both sides can bring to the objective" in policy_template
            assert "regroup for another attack" in policy_template
            assert "one numbered line per" not in policy_template
            assert "knowledge tools" in system
        manual = (directory / "workspace/reference/platform.md").read_text(encoding="utf-8")
        assert "reference/platform.md" in user
        for heading in ("Reading Observation", "Tool interaction", "Decision guidance"):
            assert heading in manual and heading not in system
        for heading in ("Game basics", "Platform execution model"):
            assert heading in manual and heading in system
        assert "call advance alone" not in (system + user).lower()
        for tool in request.tool_specs:
            if tool.kind != "knowledge":
                assert f"- {tool.name} — {tool.description}" in user
        assert ("Target roster" if race == "terran" else "At 200 supply") in policy_template
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        assert config["prompt_sha256"] == initialization.digest(
            initialization.planning_prompt(race) + initialization.USER_PROMPT)
        assert config["economy_reference_sha256"] == initialization.digest(economy)
        assert config["planning_template_sha256"] == initialization.digest(planning)
        assert config["strategic_guidance_sha256"] == initialization.digest(PLANNING_GUIDANCE)
        assert public["game_version"] == "4.10.0.75689"
        assert public["map_name"] == "KairosJunctionLE"
        assert public["starting_state"]["workers"] == {worker: 12}
        assert public["starting_state"]["economy"]["worker_count"] == 12
        assert not {"opponent", "difficulty", "enemy_style", "seed", "hidden_config"} & public.keys()
        supplied = json.dumps(seen)
        assert "18731" not in supplied and '"opponent"' not in supplied and '"enemy_style"' not in supplied
        assert result["policy"] == policy
        session = json.loads((directory / "session.json").read_text(encoding="utf-8"))
        assert session["scope"] == "initialization" and session["episode_instance"] == "instance"
        assert len(session["messages"]) == (9 if race == "terran" else 8)
        events = [json.loads(line) for line in (directory / "tool_events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [e["name"] for e in events] == ["query_unit_data", "write_file", "write_file", "submit_strategy"]
        assert ("next_step" in events[2]["result"]["data"]) == (race == "terran")
        assert ("review" in events[2]["result"]["data"]) == (race == "terran")
        if race == "terran":
            assert events[2]["result"]["data"]["review"] == {
                "planning.md": compact_plan(units[race], opening_only=True), "policy.md": policy}
            assert events[3]["round"] == events[2]["round"] + 1
        assert all(e["result"]["status"] == "ok" for e in events)
        assert env.backend.snapshot().game_time_seconds == 0
        turn.abort()
    finally:
        env.close()


def test_planning_calculator_uses_shared_producers_and_direct_costs(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    specs = tool_specs("terran")
    assert "calculate_production" not in {s.name for s in specs}
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", specs)
    call = ToolCall("calculate_production", {"units": {"siege_tank": 6, "thor": 1}})
    batch = [{"name": call.name, "arguments": call.arguments}]
    result = stage.call_tool(call)
    assert result.status == "ok"
    assert stage.tools_after(batch) == stage.tool_specs
    data = json.loads(stage.render_result(call, result))["data"]
    assert (data["minerals"], data["gas"], data["additional_supply"]) == (1200, 950, 24)
    assert data["queue_work_seconds"] == {"factory with tech lab": 235}
    repeat = ToolCall("calculate_production", {"units": {"thor": 1, "siege_tank": 6}})
    assert stage.tools_after([{"name": repeat.name, "arguments": repeat.arguments}]) == stage.tool_specs
    assert stage.tools_after(batch + [{"name": "write_file", "arguments": {}}]) == stage.tool_specs
    assert stage.tools_after(batch) == stage.tool_specs
    assert stage.tools_after([{"name": call.name, "arguments": {"units": {"thor": 2}}}]) == stage.tool_specs
    compact = json.loads(stage.render_result(repeat, stage.call_tool(repeat)))
    assert compact["note"].startswith("Repeated batch")
    assert compact["data"] == {k: v for k, v in data.items() if k != "items"}
    assert "items" in result.data
    mixed = stage.call_tool(ToolCall("calculate_production", {
        "units": {"marine": 4, "scv": 2}, "buildings": {"barracks": 1}, "research": {"stimpack": 1},
    })).data
    assert (mixed["minerals"], mixed["gas"], mixed["additional_supply"]) == (550, 100, 6)
    assert set(mixed["queue_work_seconds"]) == {"barracks", "command_center", "barracks_techlab"}
    assert not list(tmp_path.iterdir())


def test_repeated_calculation_reuses_totals_and_accepts_new_window_immediately(tmp_path, monkeypatch):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    original = initialization.calculate_production
    evaluated, offered, events = [], [], []

    def count_calculations(args, race):
        evaluated.append(args)
        return original(args, race)

    monkeypatch.setattr(initialization, "calculate_production", count_calculations)
    calc = "calculate_production"
    a = {"units": {"marine": 4}, "window_seconds": 60}
    b = {"units": {"scv": 2}}
    changed = {**a, "window_seconds": 90}
    responses = iter([
        reply((calc, a), (calc, b)),
        reply((calc, b), (calc, dict(reversed(list(a.items()))))),
        {"error": "TimeoutError", "retryable": True},
        reply((calc, changed), ("write_file", {"path": "planning.md", "content": plan()})),
        reply((calc, changed), ("write_file", {"path": "policy.md", "content": POLICY})),
        reply(("submit_strategy", {"path": "policy.md"})),
    ])

    def model(messages, tools=None):
        offered.append({t["function"]["name"] for t in tools})
        return next(responses)

    runtime = AgentRuntime(model, verbose=False, api_retry_delay_seconds=0, on_tool=events.append)
    result = runtime.run(stage)
    assert result.status == "completed"
    full = set(stage.specs)
    assert offered == [full] * 6
    assert evaluated == [a, b, changed]
    assert (runtime.api_calls, runtime.model_rounds, runtime.tool_calls) == (6, 5, 9)
    assert [e["result"]["data"].get("cached", False) for e in events[:4]] == [False, False, True, True]
    for event in events[2:4]:
        compact = json.loads(event["model_visible_result"])
        assert "queue_work_seconds" not in compact["data"] and "items" not in compact["data"]
        assert "queue_work_seconds" in event["result"]["data"]
        assert "planning.md" in compact["note"]
    assert events[4]["result"]["status"] == "ok"
    assert "cached" not in events[4]["result"]["data"]
    assert json.loads(events[4]["model_visible_result"])["data"]["queue_bounds"]["barracks"]["min_slots"] == 1
    assert events[6]["result"]["data"]["cached"]
    assert events[5]["result"]["data"]["written"]
    assert not any(m["role"] == "user" for m in runtime.messages)
    assert [m["tool_call_id"] for m in runtime.messages if m["role"] == "tool"] == [
        c["id"] for m in runtime.messages if m["role"] == "assistant" for c in m["tool_calls"]
    ]


def test_changed_or_rejected_calculations_keep_calculator_available(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    calc = "calculate_production"
    invalid = {"units": {"unknown": 1}}
    a = {"units": {"marine": 4}, "ready_slots": {"barracks": 1}}
    b = {**a, "ready_slots": {"barracks": 2}}
    responses = iter([reply((calc, args)) for args in (invalid, invalid, a, b, a)])
    events = []

    def model(messages, tools=None):
        assert calc in {t["function"]["name"] for t in tools}
        return next(responses)

    runtime = AgentRuntime(model, max_tool_rounds=5, verbose=False, on_tool=events.append)
    assert runtime.run(stage).status == "tool_round_limit"
    assert [e["result"]["status"] for e in events] == ["rejected", "rejected", "ok", "ok", "ok"]
    assert events[-1]["result"]["data"]["cached"]
    fresh = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    assert "cached" not in fresh.call_tool(ToolCall(calc, a)).data


@pytest.mark.parametrize("slots", [{"barracks": 2, "command_center": 1}, {"barracks": 2}, {}])
def test_window_sweep_shows_new_bounds_and_preserves_tools(tmp_path, slots):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    calc = "calculate_production"
    args = {"units": {"marine": 12, "scv": 3}}
    if slots:
        args["ready_slots"] = slots
    responses = iter([reply((calc, {**args, "window_seconds": t})) for t in (300, 120, 30)]
                     + [reply(("write_file", {"path": "planning.md", "content": plan()})),
                        reply((calc, {**args, "window_seconds": 60}))])
    offered, events = [], []

    def model(messages, tools=None):
        offered.append(calc in {t["function"]["name"] for t in tools})
        return next(responses)

    runtime = AgentRuntime(model, max_tool_rounds=5, verbose=False, on_tool=events.append)
    assert runtime.run(stage).status == "tool_round_limit"
    assert offered == [True] * 5
    assert all(e["result"]["status"] == "ok" and not e["result"]["data"].get("cached") for e in events)
    for e in events[1:3]:
        visible = json.loads(e["model_visible_result"])["data"]
        assert visible["window_seconds"] == e["arguments"]["window_seconds"]
        assert visible["queue_bounds"] == e["result"]["data"]["queue_bounds"]
        assert "items" not in visible
    if "command_center" in slots:
        bounds = [e["result"]["data"]["queue_bounds"]["barracks"] for e in events[:3]]
        assert len({b["min_seconds"] for b in bounds}) == 1
        assert bounds[-1]["min_deficit_seconds"] > bounds[0]["min_deficit_seconds"]


@pytest.mark.parametrize("existing", [None, "planning.md", "policy.md"])
def test_three_identical_estimates_return_to_draft_for_one_round(tmp_path, existing):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    if existing:
        (tmp_path / existing).write_text("old draft", encoding="utf-8")
    calc = ("calculate_production", {"units": {"marine": 4}})
    responses = iter([reply(calc), reply(calc), reply(calc),
                      reply(("write_file", {"path": "planning.md", "content": plan()})), reply(calc)])
    payload, _ = benchmark_runtime._request_handlers({"direct_http": True})
    choices, offered = [], []

    def model(messages, tools=None):
        offered.append({t["function"]["name"] for t in tools})
        if len(tools) == 1:
            fields = tools[0]["function"]["parameters"]["properties"]
            assert fields["path"]["enum"] == ["planning.md"]
            assert "content" in fields
        else:
            for t in tools:
                if t["function"]["name"] in ("read_file", "write_file"):
                    assert "enum" not in t["function"]["parameters"]["properties"]["path"]
        kwargs = dict(model="deepseek-v4.1-flash", messages=messages, tools=tools, temperature=0, thinking=False)
        assert payload(**kwargs)["tool_choice"] == "auto"
        token = benchmark_runtime.API_ROLE.set("initialization")
        try:
            choices.append(payload(**kwargs)["tool_choice"])
        finally:
            benchmark_runtime.API_ROLE.reset(token)
        return next(responses)

    runtime = AgentRuntime(model, max_tool_rounds=5, verbose=False)
    assert runtime.run(stage).status == "tool_round_limit"
    full = set(stage.specs)
    recovery = {"write_file", "edit_file"} if existing == "planning.md" else {"write_file"}
    assert offered == [full] * 3 + [recovery, full]
    choice = "required" if existing == "planning.md" else {"type": "function", "function": {"name": "write_file"}}
    assert choices == ["auto"] * 3 + [choice, "auto"]
    assert (tmp_path / "planning.md").read_text(encoding="utf-8") == plan()
    if existing == "policy.md":
        assert (tmp_path / existing).read_text(encoding="utf-8") == "old draft"


def test_intervening_messages_break_the_calculation_streak(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    calc = ("calculate_production", {"units": {"marine": 4}})
    outside = ("query_map_overview", {})
    responses = iter([reply(calc), reply(), reply(calc), reply(calc, outside), reply(calc), reply(outside)])
    events = []

    def model(messages, tools=None):
        assert {t["function"]["name"] for t in tools} == set(stage.specs)
        return next(responses)

    runtime = AgentRuntime(model, max_tool_rounds=6, verbose=False, on_tool=events.append)
    assert runtime.run(stage).status == "tool_round_limit"
    assert runtime.tool_calls == 6
    assert events[-1]["result"]["data"]["error"]["message"] == "Tool is not available in this stage"


def test_planning_calculator_batches_and_invalid_counts(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "zerg", tool_specs("zerg"))
    data = stage.call_tool(ToolCall("calculate_production", {"units": {"zergling": 3}})).data
    assert data["items"]["zergling"]["count"] == 4
    assert (data["minerals"], data["additional_supply"]) == (100, 2)
    for args in ({}, {"units": {}}, {"units": {"marine": 1}}, {"buildings": {"zergling": 1}},
                 {"units": {"drone": True}}, {"units": {"drone": -2}}, {"units": {"drone": 0.5}}):
        assert stage.call_tool(ToolCall("calculate_production", args)).status == "rejected"


def test_stage_rejects_gameplay_path_escape_reference_writes_and_code_policy(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    for call in (ToolCall("train", {"target": "scv", "count": 1}),
                 ToolCall("advance", {"seconds": 5}),
                 ToolCall("write_file", {"path": "../outside.md", "content": POLICY}),
                 ToolCall("write_file", {"path": "reference/economy.md", "content": POLICY}),
                 ToolCall("write_file", {"path": "reference/planning_template.md", "content": POLICY}),
                 ToolCall("write_file", {"path": "reference/platform.md", "content": POLICY})):
        assert stage.call_tool(call).status == "rejected"
    assert stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": "mode=clear"})).status == "ok"
    assert stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"})).status == "rejected"
    assert stage.submission.accepted is None


def test_submit_unwraps_policy_but_preserves_freeform_notes(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    roster = "30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors"
    expected = POLICY.replace(roster, "140 Marines")
    policy = POLICY.replace(roster, "140 Marines").replace("mobile army", "mobile\narmy").replace("1 Supply Depot", "1 Supply\n   Depot")
    planning = plan("140 Marines") + "\n## Feasibility\n- Verify the\n  supply.\n"
    for path, content in (("policy.md", policy), ("planning.md", planning)):
        assert stage.call_tool(ToolCall("write_file", {"path": path, "content": content})).status == "ok"
        assert (tmp_path / path).read_text(encoding="utf-8") == content
    assert stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"})).status == "ok"
    assert (tmp_path / "policy.md").read_text(encoding="utf-8") == expected
    assert (tmp_path / "planning.md").read_text(encoding="utf-8") == planning
    assert stage.submission.accepted["sha256"] == initialization.digest(expected)


def test_strategy_format_keeps_independent_instructions_on_separate_lines():
    from agents.react_agent.initialization.submission import unwrap_strategy_markdown

    text = (
        "## Opening and Build Order\n"
        "0:00-1:30: Train workers.\n1:30-2:30: Start gas.\n"
        "1. Build a Supply\nDepot.\n2. Train\n   Marines.\n"
        "## Army Use and Engagements\n"
        "Target: The natural.\nWhat stays home: Two units.\n"
        "Scout before moving.\nIf the route is unsafe, wait.\n"
        "- Check the approach\n  before moving.\n- Keep producing.\n"
    )
    expected = (text.replace("Supply\nDepot", "Supply Depot")
                .replace("Train\n   Marines", "Train Marines")
                .replace("approach\n  before", "approach before"))
    assert unwrap_strategy_markdown(text) == expected
    assert unwrap_strategy_markdown(expected) == expected


def test_missing_files_invalid_rosters_and_excess_supply_require_correction(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    submit = ToolCall("submit_strategy", {"path": "policy.md"})
    stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": POLICY}))
    assert stage.call_tool(submit).status == "rejected"
    stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": "  \n"}))
    assert stage.call_tool(submit).status == "rejected"
    stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": plan()}))
    for content, issue in [
        (POLICY.replace("30 Marines", "31 Marines"), "1 above target"),
        (POLICY.replace("30 Marines", "30 unknown"), "unknown"),
        (POLICY.replace("60 workers, ", ""), "worker count"),
        (POLICY.replace("30 Marines", "12 Marines, 18 Marine"), "Duplicate 'marine' entries (12 and 18)"),
        (POLICY.replace("At 200 supply", "Late game"), "Target roster"),
        (POLICY + "\n- At 200 supply — 60 workers, 140 Marines", "one"),
    ]:
        stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": content}))
        result = stage.call_tool(submit)
        assert result.status == "rejected" and issue in result.data["error"]["message"]
        assert stage.submission.accepted is None
    stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": POLICY}))
    assert stage.call_tool(submit).status == "ok"
    assert "final_supply" in stage.submission.accepted["checks"]
    assert "milestone_supply" in stage.submission.accepted["checks"]


@pytest.mark.parametrize("policy,supply", [
    (POLICY.replace("18 Siege Tanks", "10 Siege Tanks"), 176),
    (POLICY.replace("18 Siege Tanks", "10 Tanks").replace("60 workers", "72 workers"), 188),
    (POLICY.replace("30 Marines", "29 Marines"), 199),
    (POLICY.replace("4 Vikings", "3 Vikings"), 198),
])
def test_under_target_roster_reports_actual_supply_and_requires_matching_plan(tmp_path, policy, supply):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": plan()}))
    receipt = stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": policy})).data
    assert "validation_issue" not in receipt
    assert receipt["supply"] == supply
    assert any(f"{supply}/200" in note for note in receipt["notes"])
    assert receipt["review"]["policy.md"] == policy
    result = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert result.status == "rejected" and "counts differ" in result.data["error"]["message"]
    assert stage.submission.accepted is None
    roster = policy.split("At 200 supply — ")[1].split(".")[0]
    workers, units = roster.split(", ", 1)
    stage.call_tool(ToolCall("write_file", {"path": "planning.md",
                                            "content": plan(units).replace("60 workers", workers)}))
    result = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert result.status == "ok" and result.data["supply"] == supply
    assert result.data["supply_by_row"][-1] == supply
    assert (tmp_path / "policy.md").read_text(encoding="utf-8") == policy


def test_milestone_feedback_and_final_composition_consistency(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": POLICY}))
    submit = ToolCall("submit_strategy", {"path": "policy.md"})
    for text, problem in [
        ("Only notes.", "Milestone table"),
        (legacy_plan().replace("0 / 12", "2 / 14"), "Opening: computed 0 / 12"),
        (legacy_plan().replace("12 / 0", "16 workers"), "numeric pairs"),
        (legacy_plan().replace("| - |", "| 1 SCV |"), "Workers column"),
        (legacy_plan().replace("| - |", "| 70 Tanks |"), "exceeding 200"),
        (legacy_plan(), "five-column"),
    ]:
        stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": text}))
        result = stage.call_tool(submit)
        assert result.status == "rejected" and problem in result.data["error"]["message"]
    receipt = stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": plan("140 Marines")})).data
    assert "validation_issue" not in receipt
    assert receipt["supply"] == 200
    assert any("unit counts differ" in note for note in receipt["notes"])
    conflict = stage.call_tool(submit)
    assert conflict.status == "rejected" and "marine 140 vs 30" in conflict.data["error"]["message"]
    stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": plan()}))
    assert stage.call_tool(submit).status == "ok"


def test_milestones_allow_fractional_supply_and_zero_supply_support():
    from agents.react_agent.initialization.submission import check_milestone_supply
    text = legacy_plan("4 Zerglings, 46 Ravagers").replace("| - | 0 / 12", "| 1 Zergling, 1 Overlord | 0.5 / 12.5")
    with game_data(linux_snapshot()):
        check_milestone_supply(text, "zerg", (60, {"zergling": 4, "ravager": 46}))


def compact_plan(units="40 Marines, 26 Marauders, 12 Siege Tanks, 6 Medivacs", *, opening_only=False, race="terran"):
    inventory = ("21 Supply Depots, 5 Barracks, 2 Barracks Tech Labs, 3 Factories, 3 Factory Tech Labs, 2 Starports, 1 Armory"
                 if race == "terran" else "Active")
    middle = "" if opening_only else (
        f"| Build up | 12:00 | 68 SCVs, 3 bases, 4 Refineries | {inventory} | "
        "34 Marines, 20 Marauders, 10 Siege Tanks, 5 Medivacs |\n")
    return f"""## Development Milestones

| Milestone | Estimated time | Economy | Production and technology | Units by type |
| --- | --- | --- | --- | --- |
| Opening | 0:00 | 12 workers, 1 base, 0 gas | — | — |
{middle}| Full | 14:00 | 60 workers, 3 bases, 4 gas structures | {inventory} | {units} |
"""


def test_missing_draft_never_exposes_experiment_directory(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path / "hidden_difficulty_and_style", linux_snapshot(),
                                               "terran", tool_specs("terran"))
    for name in ("read_file", "submit_strategy"):
        call = ToolCall(name, {"path": "policy.md"})
        result = stage.call_tool(call)
        assert result.status == "rejected"
        assert "hidden_difficulty_and_style" not in stage.render_result(call, result)
        assert "write_file" in result.data["error"]["message"]


def test_planning_writes_report_derived_supply_before_submit(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    def write(path, content):
        return stage.call_tool(ToolCall("write_file", {"path": path, "content": content}))
    text = compact_plan()
    result = write("planning.md", text)
    assert result.status == "ok"
    assert result.data["supply_by_row"] == [12, 182, 200]
    assert result.data["final_army_direct_cost"] == {"minerals": 7000, "gas": 2750}
    assert "68" in str(result.data["notes"]) and "60" in str(result.data["notes"])
    assert (tmp_path / "planning.md").read_text(encoding="utf-8") == text
    roster = "40 Marines, 26 Marauders, 12 Siege Tanks, 6 Medivacs"
    policy = POLICY.replace("30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors", roster)
    policy = policy.replace("1. By 14:00", "1. By 12:00 — Produce Marines and Tanks in parallel.\n2. By 14:00")
    result = write("policy.md", policy.replace("26 Marauders", "24 Marauders"))
    assert result.status == "ok" and result.data["supply"] == 196
    assert any("196/200" in note for note in result.data["notes"])
    assert "validation_issue" not in result.data
    assert stage.submission.accepted is None
    assert stage.call_tool(ToolCall("edit_file", {"path": "policy.md", "old_text": "24 Marauders",
                                             "new_text": "26 Marauders"})).data["supply"] == 200
    assert stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"})).status == "ok"


def test_compact_plan_rejects_overflow_independently_of_under_target_policy(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    for path, content in (("policy.md", POLICY.replace("30 Marines", "26 Marines")),
                          ("planning.md", compact_plan().replace("60 workers", "72 workers"))):
        stage.call_tool(ToolCall("write_file", {"path": path, "content": content}))
    result = stage.call_tool(ToolCall("submit_strategy", {"path": "policy.md"}))
    assert result.status == "rejected"
    message = result.data["error"]["message"]
    assert "212" in message and "196" not in message
    assert not stage.submission.accepted


def test_all_api_attempt_usage_saved_and_failed_initialization_has_no_policy(tmp_path):
    env = Environment("fake", record_dir=tmp_path / "game")
    seen = []
    try:
        request, turn = request_for(env, env.reset(EpisodeConfig()))
        def call(messages, tools=None):
            seen.append(deepcopy(messages))
            return {"error": "TimeoutError", "retryable": True,
                    "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
        directory = tmp_path / "initialization"
        with pytest.raises(initialization.InitializationFailed, match="api_error"):
            initialization.run_initialization(request, call, directory,
                episode_instance="failed", api_attempts=5, retry_delay=0, verbose=False)
        assert len(seen) == 5 and all(m == seen[0] for m in seen)
        assert not (directory / "policy.md").exists()
        summary = json.loads((directory / "summary.json").read_text())
        assert summary["api_calls"] == 5 and len(summary["attempt_usage"]) == 5
        assert summary["model_rounds"] == 0 and summary["status"] == "api_error"
        assert len((directory / "model_calls.jsonl").read_text().splitlines()) == 5
        assert env.backend.snapshot().game_time_seconds == 0
        turn.abort()
    finally:
        env.close()


def test_multi_tool_reply_cannot_exceed_total_tool_budget(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    runtime = AgentRuntime(lambda *_args, **_kwargs: reply(
        ("write_file", {"path": "policy.md", "content": POLICY}),
        ("submit_strategy", {"path": "policy.md"})), max_tool_calls=1, verbose=False)
    assert runtime.run(stage).status == "tool_call_limit"
    assert runtime.tool_calls == 0 and not (tmp_path / "policy.md").exists()


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("guidance", [False, True])
def test_gameplay_stays_fresh_and_policy_survives_compaction(tmp_path, monkeypatch, enabled, guidance):
    from tests.unit.test_compacting_react_agent import _play, _tokens
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda: _tokens)
    gameplay_requests, initialization_requests = [], []
    gameplay_tools = []
    def call(messages, tools=None):
        gameplay_requests.append(deepcopy(messages))
        gameplay_tools.append({t["function"]["name"]: t["function"] for t in tools})
        return reply(("advance", {"seconds": 1}), content="ordinary game note " * 50)
    def initialize(messages, tools=None):
        initialization_requests.append(deepcopy(messages))
        if len(initialization_requests) == 1:
            return reply(("write_file", {"path": "planning.md", "content": plan()}))
        if len(initialization_requests) == 2:
            return reply(("write_file", {"path": "policy.md", "content": POLICY.replace("mobile army", "mobile\narmy")}),
                         content="initialization-only marker")
        return _submit_reviewed(messages)
    call.summarize = lambda *_args, **_kwargs: {"content": "Earlier production continues.", "tool_calls": []}
    options = {"record_dir": str(tmp_path), "trigger_tokens": 1,
               "keep_recent_decisions": 4, "summary_max_tokens": 1600,
               "api_attempts": 5, "max_tool_rounds": 200, "debug_logs": False,
               "pregame_strategy": enabled, "strategic_guidance": guidance}
    if enabled:
        options["shared_policy"] = prepare_run_policy(tmp_path, [EpisodeConfig()], lambda: "fake",
                                                      initialize, strategic_guidance=guidance, verbose=False)
    audit = benchmark_runtime.EpisodeAudit(tmp_path, "instance")
    agent = benchmark_runtime.RecordedCompactingAgent(call, options, audit)
    _play(agent, 8, record_dir=tmp_path / "game")
    assert len(initialization_requests) == (3 if enabled else 0)
    for requests, expected in ((initialization_requests, PLANNING_GUIDANCE),
                               (gameplay_requests, STRATEGIC_GUIDANCE)):
        for messages in requests:
            system = messages[0]["content"]
            assert system.count("You are an expert StarCraft II player") == 1
            assert "autonomous StarCraft II agent" not in system
            assert system.count(expected) == int(guidance)
            if requests is initialization_requests:
                assert ("Strategic guidance" in system) is guidance
                assert "Decision guidance" not in system
            else:
                assert ("6. Strategic guidance" in system) is guidance
                assert ("7. Decision guidance" if guidance else "6. Decision guidance") in system
    assert all(len([m for m in messages if m["role"] == "system"]) == 1 for messages in gameplay_requests)
    assert "initialization-only marker" not in json.dumps(gameplay_requests)
    assert "private budget marker" not in json.dumps(gameplay_requests)
    assert "planning_template.md" not in json.dumps(gameplay_requests)
    assert "calculate_production" not in json.dumps(gameplay_requests)
    assert "General strategic considerations" not in json.dumps(gameplay_requests)
    assert "reference/economy.md" not in json.dumps(gameplay_requests)
    assert "# Economy reference" not in json.dumps(gameplay_requests)
    assert "## Development Milestones" not in json.dumps(gameplay_requests)
    assert all(messages[0]["content"].count(initialization.POLICY_GUIDANCE) == int(enabled)
               for messages in gameplay_requests)
    assert "Develop and verify your plan in planning.md" not in json.dumps(gameplay_requests)
    if enabled:
        assert "Develop and verify your plan in planning.md" in initialization_requests[0][0]["content"]
        assert (tmp_path / "initialization/workspace/planning.md").read_text(encoding="utf-8") == plan()
        assert all(POLICY in messages[0]["content"] for messages in gameplay_requests)
        assert (tmp_path / "initialization/policy.md").read_text(encoding="utf-8") == POLICY
        reference = tmp_path / "initialization/workspace/reference/gameplay_tools.json"
        schemas = json.loads(reference.read_text(encoding="utf-8"))
        prompt = initialization_requests[0][1]["content"]
        assert "reference/gameplay_tools.json" in prompt
        assert json.dumps(schemas, ensure_ascii=False) not in prompt
        for tool in schemas:
            function = tool["function"]
            assert f"- {function['name']} — " in prompt
            assert all(sent[function["name"]] == function for sent in gameplay_tools)
    else:
        assert all("[Pre-game strategy]" not in messages[0]["content"] for messages in gameplay_requests)
        assert not (tmp_path / "initialization").exists()
    for name in ("dispatch_group", "attack_group"):
        description = gameplay_tools[0][name]["description"]
        assert description.count("mode=clear only for final cleanup") == 1
        assert "Specify a target zone for ordinary attacks" in description
    assert agent._summary_version > 0
    assert agent.keep_recent_decisions == 4 and agent.summary_max_tokens == 1600


def test_pregame_thinking_payload_is_scoped_to_initialization(tmp_path, monkeypatch):
    import tempfile
    client = benchmark_runtime.client_module
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(client, "build_chat_payload", client.build_chat_payload)
    monkeypatch.setattr(client, "urlopen", client.urlopen)
    benchmark_runtime.install_worker_hooks({
        "temp_dir": str(tmp_path), "pregame_thinking": True, "summary_max_tokens": 1600,
    })
    for role in ("initialization", "main", "compaction"):
        token = benchmark_runtime.API_ROLE.set(role)
        try:
            enabled = role == "initialization"
            payload = client.build_chat_payload(model="deepseek-v4.1-flash", messages=[],
                                                temperature=0, thinking=enabled)
            assert payload["thinking"]["type"] == ("enabled" if enabled else "disabled")
            assert payload["chat_template_kwargs"]["enable_thinking"] == enabled
            assert payload["temperature"] == 0
            assert ("max_tokens" in payload) == (role == "compaction")
        finally:
            benchmark_runtime.API_ROLE.reset(token)


@pytest.mark.parametrize("pregame_thinking", [False, True])
def test_retries_stay_in_one_planning_session_outside_gameplay_audits(tmp_path, monkeypatch, pregame_thinking):
    from tests.unit.test_compacting_react_agent import _play, _tokens
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda: _tokens)
    monkeypatch.setattr(benchmark_runtime, "install_worker_hooks", lambda _options: None)
    roles = []
    def native_factory(**settings):
        assert settings["model"] == "same-model" and settings["temperature"] == .2
        def native(messages, tools=None):
            role = benchmark_runtime.API_ROLE.get()
            assert settings["thinking"] == (role == "initialization" and pregame_thinking)
            roles.append(role)
            if role == "initialization":
                if roles.count(role) == 1:
                    return {"error": "TimeoutError", "retryable": True,
                            "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
                return _plan_then_submit(messages)
            return reply(("advance", {"seconds": 1}))
        return native
    monkeypatch.setattr(benchmark_runtime, "_NATIVE_CALL", native_factory)
    options = {"record_dir": str(tmp_path), "trigger_tokens": 32768,
               "keep_recent_decisions": 4, "summary_max_tokens": 1600, "api_attempts": 5,
               "api_timeout": 600, "max_tool_rounds": 200, "debug_logs": False, "pregame_strategy": True}
    options["pregame_thinking"] = pregame_thinking
    model = {"model_name": "same-model", "api_key": "test-private-key",
             "api_url": "http://unused.invalid/v1", "temperature": .2, "is_reasoning": False}
    options["shared_policy"] = prepare_run_policy(
        tmp_path, [EpisodeConfig()], lambda: "fake", benchmark_runtime.planning_client(model, options),
        retry_delay=0, verbose=False, thinking_requested=pregame_thinking)
    agent = benchmark_runtime.agent_factory(model, options)
    _play(agent, 1, record_dir=tmp_path / "game")
    rows = [json.loads(line) for line in agent._audit_log.path.read_text().splitlines()]
    calls = [row for row in rows if row["record_type"] == "api_call"]
    assert roles == ["initialization", "initialization", "initialization", "main"]
    planning = [json.loads(line) for line in
                (tmp_path / "initialization/model_calls.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["usage"]["prompt_tokens"] for row in planning] == [7, 120, 120]
    assert {row["episode_instance"] for row in planning} == {"shared"}
    assert [row["usage"]["prompt_tokens"] for row in calls] == [120]
    assert all(row["episode_instance"] == agent.episode_instance for row in rows)
    assert [row["thinking_requested"] for row in calls] == [False]
    assert "test-private-key" not in agent._audit_log.path.read_text()


def test_pregame_client_is_independent_of_gameplay_and_summary(tmp_path, monkeypatch):
    from tests.unit.test_compacting_react_agent import _play, _tokens
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda: _tokens)
    planner = {"model_name": "deepseek-v4.1-flash", "api_key": "private-planner",
               "api_url": "http://planner.invalid/v1"}
    player = {"model_name": "player", "api_key": "private-player",
              "api_url": "http://player.invalid/v1", "reasoning_effort": "high", "temperature": 0}
    def factory(**settings):
        def call(messages, tools=None):
            role = benchmark_runtime.API_ROLE.get()
            selected = planner if role == "initialization" else player
            assert settings["model"] == selected["model_name"]
            assert settings["api_key"] == selected["api_key"]
            assert settings["base_url"] == selected["api_url"]
            payload = settings["payload_builder"](model=settings["model"], messages=messages,
                                                  temperature=settings["temperature"])
            if role == "initialization":
                assert not settings["thinking"] and payload["thinking"]["type"] == "disabled"
                assert "reasoning_effort" not in payload
                return _plan_then_submit(messages)
            assert payload["reasoning_effort"] == "high"
            if role == "compaction":
                return reply(content="Summary")
            return reply(("advance", {"seconds": 1}))
        return call
    monkeypatch.setattr(benchmark_runtime, "_NATIVE_CALL", factory)
    options = {"record_dir": str(tmp_path), "trigger_tokens": 32768,
               "keep_recent_decisions": 4, "summary_max_tokens": 1600, "api_attempts": 1,
               "api_timeout": 60, "max_tool_rounds": 200, "debug_logs": False, "pregame_strategy": True}
    options["pregame_thinking"] = False
    options["shared_policy"] = prepare_run_policy(
        tmp_path, [EpisodeConfig()], lambda: "fake", benchmark_runtime.planning_client(planner, options),
        model_name=planner["model_name"], verbose=False)
    agent = benchmark_runtime.agent_factory(player, options)
    _play(agent, 1, record_dir=tmp_path / "game")
    agent.summarize_llm([{"role": "user", "content": "Summarize"}])
    config = tmp_path / "initialization" / "config.json"
    assert json.loads(config.read_text(encoding="utf-8"))["model"] == planner["model_name"]
    audit = agent._audit_log.path.read_text(encoding="utf-8")
    calls = [row for row in map(json.loads, audit.splitlines()) if row["record_type"] == "api_call"]
    assert [(c["role"], c["model_requested"], c["reasoning_effort_requested"]) for c in calls] == [
        ("main", "player", "high"),
        ("compaction", "player", "high")]
    assert "private-planner" not in audit and "private-player" not in audit


@pytest.mark.parametrize("mixed_maps", [False, True])
def test_cli_records_explicit_condition_hashes_and_only_a_known_public_map(tmp_path, monkeypatch, capsys, mixed_maps):
    from agents.react_agent import benchmark
    monkeypatch.setattr(benchmark, "ReferenceTokenCounter", lambda: object())
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"llm_agents_pool": {"deepseek-v4.1-flash": {
        "model_name": "deepseek-v4.1-flash", "api_url": "http://planner.invalid/v1", "api_key": "secret-planner"},
        "mock": {
        "model_name": "mock", "api_url": "http://unused.invalid/v1", "api_key": "not-for-records",
        "temperature": .2, "is_reasoning": False}}}))
    cases = [{"case_id": "hard_macro", "episode": {"opponent": "hard", "enemy_style": "macro"}}]
    if mixed_maps:
        cases.append({"case_id": "other", "episode": {"map_name": "AcropolisLE"}})
    suite = tmp_path / "suite.json"
    suite.write_text(json.dumps({"schema_version": "1", "suite_id": "pregame", "suite_version": "1",
        "purpose": "evaluation", "repetitions": 1, "game_seeds": [1], "max_decisions": 10,
        "episode_defaults": {"race": "terran", "enemy_race": "terran", "map_name": "KairosJunctionLE",
                             "opponent": "hard", "blocking_decisions": True, "game_time_limit_seconds": 30},
        "cases": cases}))
    assert benchmark.main(["--config", str(config), "--model-key", "mock", "--suite", str(suite),
        "--record-dir", str(tmp_path / "run"), "--pregame-strategy", "--dry-run"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["pregame_strategy"] is True
    assert output["model"] == "mock"
    assert output["initialization"]["model"] == "deepseek-v4.1-flash"
    assert output["initialization"]["temperature"] == 0.0
    assert "secret-planner" not in json.dumps(output)
    assert initialization.metadata().items() <= output["initialization"].items()
    assert output["initialization"]["max_model_rounds"] == 200
    assert output["initialization"]["max_tool_calls"] == 200
    assert output["initialization_public_map_name"] == (None if mixed_maps else "KairosJunctionLE")
    assert not (tmp_path / "run").exists()
    assert benchmark.main(["--config", str(config), "--model-key", "mock", "--suite", str(suite),
        "--record-dir", str(tmp_path / "run"), "--pregame-strategy", "--pregame-thinking",
        "--pregame-model-key", "mock", "--dry-run"]) == 0
    enabled = json.loads(capsys.readouterr().out)
    assert enabled["initialization"]["model"] == "mock"
    assert enabled["thinking"] is False and enabled["initialization"]["thinking_requested"] is True


def test_failed_shared_session_cannot_redraw_or_start_a_game(tmp_path):
    calls = []
    def fail(messages, tools):
        calls.append(True)
        return {"error": "HTTPError", "http_status": 401, "retryable": False}

    for _ in range(2):
        with pytest.raises(initialization.InitializationFailed):
            prepare_run_policy(tmp_path, [EpisodeConfig()], lambda: "fake", fail, verbose=False)
    assert calls == [True]
    with pytest.raises(ValueError, match="must prepare"):
        benchmark_runtime.RecordedCompactingAgent(None, {"pregame_strategy": True}, None)


def test_one_submission_across_maps_episodes_and_resume(tmp_path, monkeypatch):
    from tests.unit.test_compacting_react_agent import _play, _tokens
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda: _tokens)
    calls = []
    def plan_once(messages, tools):
        calls.append(deepcopy(messages))
        return _plan_then_submit(messages)
    configs = [EpisodeConfig(map_name=m, opponent=d, enemy_style="air", seed=27419)
               for m in ("KairosJunctionLE", "AcropolisLE") for d in ("hard", "veryhard")]
    openings = public_openings(configs)
    assert len(openings) == 2 and all(c.seed is None for c in openings)
    policy = prepare_run_policy(tmp_path, openings, lambda: "fake", plan_once, verbose=False)
    root = tmp_path / "initialization"
    match = json.loads((root / "config.json").read_text(encoding="utf-8"))["public_match"]
    assert match["map_names"] == ["AcropolisLE", "KairosJunctionLE"] and "map_name" not in match
    assert not {"opponent", "difficulty", "enemy_style", "seed"} & match.keys()
    assert "27419" not in json.dumps(calls)
    def no_probe():
        pytest.fail("Resume must not probe the opening again")
    resumed = prepare_run_policy(tmp_path, openings, no_probe, plan_once, expected_sha256=policy["sha256"])
    assert resumed == policy
    systems = []
    def play(messages, tools=None):
        systems.append(messages[0]["content"])
        return reply(("advance", {"seconds": 1}))
    play.summarize = play
    for instance, frozen in enumerate([policy, resumed]):
        options = {"record_dir": str(tmp_path), "trigger_tokens": 0, "keep_recent_decisions": 4,
                   "summary_max_tokens": 1600, "api_attempts": 1, "max_tool_rounds": 20,
                   "debug_logs": False, "pregame_strategy": True, "shared_policy": frozen}
        agent = benchmark_runtime.RecordedCompactingAgent(
            play, options, benchmark_runtime.EpisodeAudit(tmp_path, str(instance)))
        _play(agent, 1, record_dir=tmp_path / f"game{instance}")
    assert len(systems) == 2 and systems[0] == systems[1]
    assert systems[0].count(POLICY) == 1 and "private budget marker" not in systems[0]
    (root / "policy.md").write_text(POLICY + "changed", encoding="utf-8")
    with pytest.raises(initialization.InitializationFailed, match="does not match"):
        prepare_run_policy(tmp_path, openings, no_probe, plan_once, expected_sha256=policy["sha256"])
    assert len(calls) == 2


@pytest.mark.parametrize("different", [dict(race="zerg"), dict(enemy_race="protoss"),
                                       dict(game_time_limit_seconds=1200)])
def test_shared_plan_requires_comparable_scenarios(different):
    with pytest.raises(ValueError, match="matchup"):
        public_openings([EpisodeConfig(), EpisodeConfig(**different)])
