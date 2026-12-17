"""Independent planning sessions using real file/query tools and a fake game."""
from copy import deepcopy
import json

import pytest

from agents.react_agent import benchmark_runtime
from agents.react_agent.prompts import PLANNING_GUIDANCE, STRATEGIC_GUIDANCE
from agents.react_agent.initialization import stage as initialization
from agents.react_agent.initialization.runtime import AgentRuntime
from sc2bench_env import Environment
from sc2bench_env.catalog.knowledge import game_data, require_snapshot_match
from sc2bench_env.interface.agent import AgentInput, AgentStopped
from sc2bench_env.interface.config import EpisodeConfig
from sc2bench_env.interface.observations import agent_observation_view
from sc2bench_env.interface.tools import ToolCall


POLICY = """# Mobile Pressure

## Overall Strategy
- Use a mobile army to pressure exposed expansions.
- Reach three bases and four gas structures.
- At 200 supply — 60 workers, 30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors.

## Macro Management

**Opening and Build Order**

1. Reach 1 Supply Depot, 1 Barracks and 16 SCVs.
2. Once the Barracks is ready, train 2 Marines and expand to 2 bases.

**Production Priorities**

- Maintain worker and army production.
- Add production when income supports it.

## Military Strategy
- Scout expansions and army movement.
- Commit with reinforcements ready and withdraw from unfavorable engagements.
- Defend earlier against visible pressure.
"""


def plan(units="30 Marines, 12 Marauders, 18 Siege Tanks, 6 Medivacs, 4 Vikings, 2 Thors"):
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

        def call(messages, tools=None):
            seen.append(deepcopy(messages))
            names = {t["function"]["name"] for t in tools}
            assert names == {"query_unit_data", "query_building_data", "query_research_data",
                             "query_prerequisite_path", "query_race_data", "calculate_production", "read_file", "write_file",
                             "edit_file", "submit_strategy"}
            if len(seen) == 1:
                return reply(("query_unit_data", {"race": race, "names": [worker]}), content="stage-only note")
            assert messages[-1]["role"] == "tool" and "Status: ok" in messages[-1]["content"]
            return reply(("write_file", {"path": "planning.md", "content": plan(units[race])}),
                         ("write_file", {"path": "policy.md", "content": policy}),
                         ("submit_strategy", {"path": "policy.md"}))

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
            "## Overall Strategy", "## Macro Management", "**Opening and Build Order**",
            "**Production Priorities**", "## Military Strategy",
        ]
        planning = initialization.PLANNING_TEMPLATE.read_text(encoding="utf-8")
        assert (directory / "workspace/reference/planning_template.md").read_text(encoding="utf-8") == planning
        assert seen[0][1]["content"].count(planning) == 1
        economy = initialization.ECONOMY_REFERENCE.read_text(encoding="utf-8")
        assert (directory / "workspace/reference/economy.md").read_text(encoding="utf-8") == economy
        assert seen[0][1]["content"].count(economy) == 1
        assert "General strategic considerations" not in seen[0][1]["content"]
        assert "| Milestone |" in planning and "| Army / total supply |" in planning
        assert "At 200 supply" in policy_template
        config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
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
        assert len(session["messages"]) == 8
        events = [json.loads(line) for line in (directory / "tool_events.jsonl").read_text(encoding="utf-8").splitlines()]
        assert [e["name"] for e in events] == ["query_unit_data", "write_file", "write_file", "submit_strategy"]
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
    assert stage.validate_calls(batch) is None
    result = stage.call_tool(call)
    assert result.status == "ok"
    data = json.loads(stage.render_result(call, result))["data"]
    assert (data["minerals"], data["gas"], data["additional_supply"]) == (1200, 950, 24)
    assert data["queue_work_seconds"] == {"factory with tech lab": 235}
    repeat = ToolCall("calculate_production", {"units": {"thor": 1, "siege_tank": 6}})
    assert "identical inputs" in stage.validate_calls([{"name": repeat.name, "arguments": repeat.arguments}])
    assert stage.validate_calls(batch + [{"name": "write_file", "arguments": {}}]) is None
    assert stage.validate_calls(batch) is None
    assert stage.validate_calls([{"name": call.name, "arguments": {"units": {"thor": 2}}}]) is None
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
    policy = ("# Title\n\n## Opening\nFirst line\ncontinued.\n\n"
              "1. **Start** with a\n   Depot.\n2. Add a Barracks.\n- Train\n  workers.\n- Expand.\n")
    expected = ("# Title\n\n## Opening\nFirst line continued.\n\n"
                "1. **Start** with a Depot.\n2. Add a Barracks.\n- Train workers.\n- Expand.\n")
    planning = plan("140 Marines") + "\n## Feasibility\n- Verify the\n  supply.\n"
    target = "- At 200 supply — 60 SCVs, 140 Marines.\n"
    policy += target
    expected += target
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


def test_supply_mismatch_returns_actionable_feedback_and_accepts_correction(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    submit = ToolCall("submit_strategy", {"path": "policy.md"})
    stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": POLICY}))
    assert stage.call_tool(submit).status == "rejected"
    stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": "  \n"}))
    assert stage.call_tool(submit).status == "rejected"
    stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": plan()}))
    for content, issue in [
        (POLICY.replace("18 Siege Tanks", "10 Siege Tanks"), "Add 24 supply"),
        (POLICY.replace("18 Siege Tanks", "10 Tanks").replace("60 workers", "72 workers"), "188"),
        (POLICY.replace("30 Marines", "31 Marines"), "Remove 1 supply"),
        (POLICY.replace("30 Marines", "29 Marines"), "marine 29 x 1 = 29"),
        (POLICY.replace("4 Vikings", "3 Vikings"), "viking 3 x 2 = 6"),
        (POLICY.replace("30 Marines", "30 unknown"), "unknown"),
        (POLICY.replace("60 workers, ", ""), "worker count"),
        (POLICY.replace("30 Marines", "12 Marines, 18 Marine"), "once"),
        (POLICY.replace("At 200 supply", "Late game"), "At 200 supply"),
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


def test_milestone_feedback_and_final_composition_consistency(tmp_path):
    from sc2bench_env.interface.tools import tool_specs
    stage = initialization.InitializationStage(tmp_path, linux_snapshot(), "terran", tool_specs("terran"))
    stage.call_tool(ToolCall("write_file", {"path": "policy.md", "content": POLICY}))
    submit = ToolCall("submit_strategy", {"path": "policy.md"})
    for text, problem in [
        ("Only notes.", "Milestone table"),
        (plan().replace("0 / 12", "2 / 14"), "Opening: computed 0 / 12"),
        (plan().replace("12 / 0", "16 workers"), "numeric pairs"),
        (plan().replace("| - |", "| 1 SCV |"), "Workers column"),
        (plan().replace("| - |", "| 70 Tanks |"), "exceeding 200"),
        (plan("140 Marines"), "align the final worker and unit counts"),
    ]:
        stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": text}))
        result = stage.call_tool(submit)
        assert result.status == "rejected" and problem in result.data["error"]["message"]
    text = plan().replace("| - | 0 / 12", "| 1 Siege Tank, 1 Medivac | 5 / 17")
    stage.call_tool(ToolCall("write_file", {"path": "planning.md", "content": text}))
    assert stage.call_tool(submit).status == "ok"


def test_milestones_allow_fractional_supply_and_zero_supply_support():
    from agents.react_agent.initialization.submission import check_milestone_supply
    text = plan("4 Zerglings, 46 Ravagers").replace("| - | 0 / 12", "| 1 Zergling, 1 Overlord | 0.5 / 12.5")
    with game_data(linux_snapshot()):
        check_milestone_supply(text, "zerg", (60, {"zergling": 4, "ravager": 46}))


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
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda _path: _tokens)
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
        return reply(("write_file", {"path": "policy.md", "content": POLICY.replace("mobile army", "mobile\narmy")}),
                     ("submit_strategy", {"path": "policy.md"}), content="initialization-only marker")
    call.initialize = initialize
    call.summarize = lambda *_args, **_kwargs: {"content": "Earlier production continues.", "tool_calls": []}
    options = {"record_dir": str(tmp_path), "tokenizer_dir": "unused", "trigger_tokens": 1,
               "keep_recent_decisions": 4, "summary_max_tokens": 1600,
               "api_attempts": 5, "max_tool_rounds": 200, "debug_logs": False,
               "pregame_strategy": enabled, "strategic_guidance": guidance}
    audit = benchmark_runtime.EpisodeAudit(tmp_path, "instance")
    agent = benchmark_runtime.RecordedCompactingAgent(call, options, audit)
    _play(agent, 8, record_dir=tmp_path / "game")
    assert len(initialization_requests) == (2 if enabled else 0)
    for requests, expected in ((initialization_requests, PLANNING_GUIDANCE),
                               (gameplay_requests, STRATEGIC_GUIDANCE)):
        for messages in requests:
            system = messages[0]["content"]
            assert system.count("You are an expert StarCraft II player") == 1
            assert "autonomous StarCraft II agent" not in system
            assert system.count(expected) == int(guidance)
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
        assert (tmp_path / "initialization/instance/workspace/planning.md").read_text(encoding="utf-8") == plan()
        assert all(POLICY in messages[0]["content"] for messages in gameplay_requests)
        assert (tmp_path / "initialization/instance/policy.md").read_text(encoding="utf-8") == POLICY
        reference = tmp_path / "initialization/instance/workspace/reference/gameplay_tools.json"
        schemas = json.loads(reference.read_text(encoding="utf-8"))
        prompt = initialization_requests[0][1]["content"]
        assert json.dumps(schemas, ensure_ascii=False) in prompt
        for tool in schemas:
            function = tool["function"]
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
def test_native_callback_audits_initialization_retries_with_same_instance(tmp_path, monkeypatch, pregame_thinking):
    from tests.unit.test_compacting_react_agent import _play, _tokens
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda _path: _tokens)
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
                return reply(("write_file", {"path": "planning.md", "content": plan()}),
                             ("write_file", {"path": "policy.md", "content": POLICY}),
                             ("submit_strategy", {"path": "policy.md"}))
            return reply(("advance", {"seconds": 1}))
        return native
    monkeypatch.setattr(benchmark_runtime, "_NATIVE_CALL", native_factory)
    options = {"record_dir": str(tmp_path), "tokenizer_dir": "unused", "trigger_tokens": 32768,
               "keep_recent_decisions": 4, "summary_max_tokens": 1600, "api_attempts": 5,
               "api_timeout": 600, "max_tool_rounds": 200, "debug_logs": False, "pregame_strategy": True}
    options["pregame_thinking"] = pregame_thinking
    model = {"model_name": "same-model", "api_key": "test-private-key",
             "api_url": "http://unused.invalid/v1", "temperature": .2, "is_reasoning": False}
    agent = benchmark_runtime.agent_factory(model, options)
    _play(agent, 1, record_dir=tmp_path / "game")
    rows = [json.loads(line) for line in agent._audit_log.path.read_text().splitlines()]
    calls = [row for row in rows if row["record_type"] == "api_call"]
    assert roles == ["initialization", "initialization", "main"]
    assert [row["usage"]["prompt_tokens"] for row in calls] == [7, 120, 120]
    assert all(row["episode_instance"] == agent.episode_instance for row in rows)
    assert [row["thinking_requested"] for row in calls] == [pregame_thinking, pregame_thinking, False]
    assert "test-private-key" not in agent._audit_log.path.read_text()


@pytest.mark.parametrize("mixed_maps", [False, True])
def test_cli_records_explicit_condition_hashes_and_only_a_known_public_map(tmp_path, monkeypatch, capsys, mixed_maps):
    from agents.react_agent import benchmark
    monkeypatch.setattr(benchmark, "ReferenceTokenCounter", lambda _path: object())
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"llm_agents_pool": {"mock": {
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
    assert output["initialization"] == initialization.metadata()
    assert output["initialization"]["max_model_rounds"] == 200
    assert output["initialization"]["max_tool_calls"] == 200
    assert output["initialization_public_map_name"] == (None if mixed_maps else "KairosJunctionLE")
    assert not (tmp_path / "run").exists()
    assert benchmark.main(["--config", str(config), "--model-key", "mock", "--suite", str(suite),
        "--record-dir", str(tmp_path / "run"), "--pregame-strategy", "--pregame-thinking", "--dry-run"]) == 0
    enabled = json.loads(capsys.readouterr().out)
    assert enabled["thinking"] is False and enabled["initialization"]["thinking_requested"] is True


def test_initialization_failure_stops_attempt_and_never_calls_gameplay(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark_runtime, "ReferenceTokenCounter", lambda _path: lambda *_args: 1)
    called = []
    def call(*_args, **_kwargs):
        called.append(True)
        return reply(("advance", {"seconds": 1}))
    call.initialize = lambda *_args, **_kwargs: {"error": "HTTPError", "http_status": 401, "retryable": False}
    call.summarize = lambda *_args, **_kwargs: {}
    options = {"record_dir": str(tmp_path), "tokenizer_dir": "unused", "trigger_tokens": 32768,
               "keep_recent_decisions": 4, "summary_max_tokens": 1600, "api_attempts": 5,
               "max_tool_rounds": 200, "debug_logs": False, "pregame_strategy": True}
    audit = benchmark_runtime.EpisodeAudit(tmp_path, "failed-instance")
    agent = benchmark_runtime.RecordedCompactingAgent(call, options, audit)
    env = Environment("fake", record_dir=tmp_path / "game")
    try:
        request, turn = request_for(env, env.reset(EpisodeConfig()))
        for _ in range(2):
            with pytest.raises(AgentStopped) as failure:
                agent(request)
            assert failure.value.agent_context["episode_instance"] == "failed-instance"
            assert failure.value.agent_context["initialization_failed"] is True
        assert not called and not agent.messages
        turn.abort()
    finally:
        env.close()
